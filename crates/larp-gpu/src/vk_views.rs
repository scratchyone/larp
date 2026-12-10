//! The host views the layer makes, as `larp_rhi::TextureView`s for the
//! Vulkan backend (lane P6; feature `vulkan`).
//!
//! The D3D12 path describes every host view it makes with a D3D12 view
//! description (`descriptor::host` for shader views, `host`/`list` for
//! render and depth targets). This module reads those same descriptions,
//! so a view on Vulkan names the same format, plane, mips, layers and shape
//! as its D3D12 twin:
//! - formats pass through as `Format::Dxgi`. They are already the host's
//!   (`resource::pc_format`, `resource::target_format`), as the D3D12 path
//!   made them;
//! - the depth-plane and stencil-plane view formats (R24_UNORM_X8 /
//!   X24_G8 / R32_FLOAT_X8X24 / X32_G8X24, and the D3D12 `PlaneSlice` 1) pick
//!   the plane;
//! - a volume's W slices are layers of a 2D-array target view, and cube
//!   faces are 6n layers.

use larp_rhi::{Format, Plane, TextureView, ViewShape};
use larp_rhi::vk::{Texture, VkDevice};
use windows::Win32::Graphics::Direct3D12::*;

/// A host view's shape, as `TextureView` takes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Parts {
    /// The view's DXGI format; `None` for DXGI_FORMAT_UNKNOWN (the resource's own).
    pub(crate) format: Option<u32>,
    pub(crate) plane: Plane,
    pub(crate) mip: u32,
    pub(crate) mips: u32,
    pub(crate) layer: u32,
    pub(crate) layers: u32,
    pub(crate) shape: ViewShape,
    /// DSV read-only depth / stencil (D3D12_DSV_FLAGS).
    pub(crate) read_only: (bool, bool),
}

impl Parts {
    /// The view of `texture` these parts describe.
    pub(crate) fn of<'a>(&self, texture: &'a Texture) -> TextureView<'a, VkDevice> {
        TextureView {
            texture,
            format: self.format.and_then(|f| view_format(f, texture.desc.format.dxgi())).map(Format::Dxgi),
            plane: self.plane,
            mip: self.mip,
            mips: self.mips,
            layer: self.layer,
            layers: self.layers,
            shape: self.shape,
        }
    }
}

/// The format a view of `format` names on a texture made in `own`, as the
/// D3D12 path's views do: the console's own formats as the host's
/// (`resource::pc_format`), and a stand-in texture's views in the stand-in
/// (`resource::view_format`, `target_format`). `None`: the texture's own.
fn view_format(format: u32, own: u32) -> Option<u32> {
    let f = larp_vkfmt::image::host_format(format);
    if f == own {
        return None;
    }
    if larp_vkfmt::image::STAND_INS.iter().any(|&(from, to)| from == f && to == own) {
        return None;
    }
    Some(f)
}

fn format(f: i32) -> Option<u32> {
    (f != 0).then_some(f as u32)
}

/// The plane a shader view of `format` with `plane_slice` reads.
fn plane(format: Option<u32>, plane_slice: u32) -> Plane {
    use larp_vkfmt::table::Kind;
    match format.and_then(larp_vkfmt::table::info).map(|i| i.kind) {
        Some(Kind::StencilPlane) => Plane::Stencil,
        Some(Kind::DepthPlane) => Plane::Depth,
        _ if plane_slice == 1 => Plane::Stencil,
        _ => Plane::Color,
    }
}

/// D3D12 takes `u32::MAX` (and -1 as MipLevels) for "the rest".
fn rest(n: u32) -> u32 {
    if n == u32::MAX || n == 0 { u32::MAX } else { n }
}

fn parts(format: Option<u32>, plane: Plane, mip: u32, mips: u32, layer: u32, layers: u32, shape: ViewShape) -> Parts {
    Parts { format, plane, mip, mips, layer, layers, shape, read_only: (false, false) }
}

/// A render target view.
pub(crate) fn rtv(d: &D3D12_RENDER_TARGET_VIEW_DESC) -> Option<Parts> {
    let f = format(d.Format.0);
    let p = |mip, layer, layers, shape| Some(parts(f, Plane::Color, mip, 1, layer, layers, shape));
    // SAFETY: the union member the dimension names.
    unsafe {
        match d.ViewDimension {
            D3D12_RTV_DIMENSION_TEXTURE1D => p(d.Anonymous.Texture1D.MipSlice, 0, 1, ViewShape::D1),
            D3D12_RTV_DIMENSION_TEXTURE1DARRAY => {
                let a = d.Anonymous.Texture1DArray;
                p(a.MipSlice, a.FirstArraySlice, rest(a.ArraySize), ViewShape::D1Array)
            }
            D3D12_RTV_DIMENSION_TEXTURE2D => p(d.Anonymous.Texture2D.MipSlice, 0, 1, ViewShape::D2),
            D3D12_RTV_DIMENSION_TEXTURE2DARRAY => {
                let a = d.Anonymous.Texture2DArray;
                p(a.MipSlice, a.FirstArraySlice, rest(a.ArraySize), ViewShape::D2Array)
            }
            D3D12_RTV_DIMENSION_TEXTURE2DMS => p(0, 0, 1, ViewShape::D2),
            D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY => {
                let a = d.Anonymous.Texture2DMSArray;
                p(0, a.FirstArraySlice, rest(a.ArraySize), ViewShape::D2Array)
            }
            // W slices of a volume: layers of a 2D-array view (the image is
            // 2D_ARRAY_COMPATIBLE, larp_vkfmt::image::plan).
            D3D12_RTV_DIMENSION_TEXTURE3D => {
                let a = d.Anonymous.Texture3D;
                p(a.MipSlice, a.FirstWSlice, rest(a.WSize), ViewShape::Auto)
            }
            _ => None,
        }
    }
}

/// A depth-stencil view.
pub(crate) fn dsv(d: &D3D12_DEPTH_STENCIL_VIEW_DESC) -> Option<Parts> {
    let f = format(d.Format.0);
    let ro = (d.Flags.0 & D3D12_DSV_FLAG_READ_ONLY_DEPTH.0 != 0, d.Flags.0 & D3D12_DSV_FLAG_READ_ONLY_STENCIL.0 != 0);
    // SAFETY: the union member the dimension names.
    let p = unsafe {
        match d.ViewDimension {
            D3D12_DSV_DIMENSION_TEXTURE1D => parts(f, Plane::Color, d.Anonymous.Texture1D.MipSlice, 1, 0, 1, ViewShape::D1),
            D3D12_DSV_DIMENSION_TEXTURE1DARRAY => {
                let a = d.Anonymous.Texture1DArray;
                parts(f, Plane::Color, a.MipSlice, 1, a.FirstArraySlice, rest(a.ArraySize), ViewShape::D1Array)
            }
            D3D12_DSV_DIMENSION_TEXTURE2D => parts(f, Plane::Color, d.Anonymous.Texture2D.MipSlice, 1, 0, 1, ViewShape::D2),
            D3D12_DSV_DIMENSION_TEXTURE2DARRAY => {
                let a = d.Anonymous.Texture2DArray;
                parts(f, Plane::Color, a.MipSlice, 1, a.FirstArraySlice, rest(a.ArraySize), ViewShape::D2Array)
            }
            D3D12_DSV_DIMENSION_TEXTURE2DMS => parts(f, Plane::Color, 0, 1, 0, 1, ViewShape::D2),
            D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY => {
                let a = d.Anonymous.Texture2DMSArray;
                parts(f, Plane::Color, 0, 1, a.FirstArraySlice, rest(a.ArraySize), ViewShape::D2Array)
            }
            _ => return None,
        }
    };
    Some(Parts { read_only: ro, ..p })
}

/// A shader resource view of a texture (`None` for buffers, ray-tracing
/// structures and an unknown dimension).
pub(crate) fn srv(d: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> Option<Parts> {
    let f = format(d.Format.0);
    // SAFETY: the union member the dimension names.
    unsafe {
        Some(match d.ViewDimension {
            D3D12_SRV_DIMENSION_TEXTURE1D => {
                let a = d.Anonymous.Texture1D;
                parts(f, plane(f, 0), a.MostDetailedMip, rest(a.MipLevels), 0, 1, ViewShape::D1)
            }
            D3D12_SRV_DIMENSION_TEXTURE1DARRAY => {
                let a = d.Anonymous.Texture1DArray;
                parts(f, plane(f, 0), a.MostDetailedMip, rest(a.MipLevels), a.FirstArraySlice, rest(a.ArraySize), ViewShape::D1Array)
            }
            D3D12_SRV_DIMENSION_TEXTURE2D => {
                let a = d.Anonymous.Texture2D;
                parts(f, plane(f, a.PlaneSlice), a.MostDetailedMip, rest(a.MipLevels), 0, 1, ViewShape::D2)
            }
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                let a = d.Anonymous.Texture2DArray;
                parts(f, plane(f, a.PlaneSlice), a.MostDetailedMip, rest(a.MipLevels), a.FirstArraySlice, rest(a.ArraySize), ViewShape::D2Array)
            }
            D3D12_SRV_DIMENSION_TEXTURE2DMS => parts(f, plane(f, 0), 0, 1, 0, 1, ViewShape::D2),
            D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY => {
                let a = d.Anonymous.Texture2DMSArray;
                parts(f, plane(f, 0), 0, 1, a.FirstArraySlice, rest(a.ArraySize), ViewShape::D2Array)
            }
            D3D12_SRV_DIMENSION_TEXTURE3D => {
                let a = d.Anonymous.Texture3D;
                parts(f, plane(f, 0), a.MostDetailedMip, rest(a.MipLevels), 0, 1, ViewShape::D3)
            }
            D3D12_SRV_DIMENSION_TEXTURECUBE => {
                let a = d.Anonymous.TextureCube;
                parts(f, plane(f, 0), a.MostDetailedMip, rest(a.MipLevels), 0, 1, ViewShape::Cube)
            }
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
                let a = d.Anonymous.TextureCubeArray;
                // `layer` is the first face; `layers` counts cubes.
                parts(f, plane(f, 0), a.MostDetailedMip, rest(a.MipLevels), a.First2DArrayFace, rest(a.NumCubes), ViewShape::CubeArray)
            }
            _ => return None,
        })
    }
}

/// An unordered access view of a texture (`None` for buffers).
pub(crate) fn uav(d: &D3D12_UNORDERED_ACCESS_VIEW_DESC) -> Option<Parts> {
    let f = format(d.Format.0);
    // SAFETY: the union member the dimension names.
    unsafe {
        Some(match d.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE1D => parts(f, Plane::Color, d.Anonymous.Texture1D.MipSlice, 1, 0, 1, ViewShape::D1),
            D3D12_UAV_DIMENSION_TEXTURE1DARRAY => {
                let a = d.Anonymous.Texture1DArray;
                parts(f, Plane::Color, a.MipSlice, 1, a.FirstArraySlice, rest(a.ArraySize), ViewShape::D1Array)
            }
            D3D12_UAV_DIMENSION_TEXTURE2D => parts(f, Plane::Color, d.Anonymous.Texture2D.MipSlice, 1, 0, 1, ViewShape::D2),
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                let a = d.Anonymous.Texture2DArray;
                parts(f, Plane::Color, a.MipSlice, 1, a.FirstArraySlice, rest(a.ArraySize), ViewShape::D2Array)
            }
            D3D12_UAV_DIMENSION_TEXTURE3D => {
                let a = d.Anonymous.Texture3D;
                parts(f, Plane::Color, a.MipSlice, 1, a.FirstWSlice, rest(a.WSize), ViewShape::D3)
            }
            _ => return None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    #[test]
    fn console_and_stand_in_formats_name_the_textures_own() {
        assert_eq!(view_format(118, 45), None);
        assert_eq!(view_format(119, 45), Some(46));
        assert_eq!(view_format(86, 28), None);
        assert_eq!(view_format(67, 10), None);
        assert_eq!(view_format(67, 42), Some(67));
        assert_eq!(view_format(29, 27), Some(29));
    }

    #[test]
    fn targets_name_one_mip_and_their_layers() {
        let mut d = D3D12_RENDER_TARGET_VIEW_DESC { Format: DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2DARRAY, ..Default::default() };
        d.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_RTV { MipSlice: 2, FirstArraySlice: 3, ArraySize: 4, PlaneSlice: 0 };
        let p = rtv(&d).unwrap();
        assert_eq!((p.format, p.mip, p.mips, p.layer, p.layers, p.shape), (Some(29), 2, 1, 3, 4, ViewShape::D2Array));
        let mut v = D3D12_RENDER_TARGET_VIEW_DESC { ViewDimension: D3D12_RTV_DIMENSION_TEXTURE3D, ..Default::default() };
        v.Anonymous.Texture3D = D3D12_TEX3D_RTV { MipSlice: 1, FirstWSlice: 5, WSize: u32::MAX };
        let p = rtv(&v).unwrap();
        assert_eq!((p.format, p.mip, p.layer, p.layers), (None, 1, 5, u32::MAX));
    }

    #[test]
    fn depth_views_keep_their_read_only_planes() {
        let mut d = D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: DXGI_FORMAT_D24_UNORM_S8_UINT,
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
            Flags: D3D12_DSV_FLAG_READ_ONLY_DEPTH,
            ..Default::default()
        };
        d.Anonymous.Texture2D = D3D12_TEX2D_DSV { MipSlice: 0 };
        let p = dsv(&d).unwrap();
        assert_eq!((p.format, p.read_only, p.plane), (Some(45), (true, false), Plane::Color));
    }

    #[test]
    fn shader_views_pick_planes_and_cubes() {
        let mut s = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_X24_TYPELESS_G8_UINT,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            ..Default::default()
        };
        s.Anonymous.Texture2D = D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: u32::MAX, PlaneSlice: 1, ResourceMinLODClamp: 0.0 };
        let p = srv(&s).unwrap();
        assert_eq!((p.plane, p.mips), (Plane::Stencil, u32::MAX));
        let mut d = s;
        d.Format = DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
        d.Anonymous.Texture2D.PlaneSlice = 0;
        assert_eq!(srv(&d).unwrap().plane, Plane::Depth);
        let mut c = s;
        c.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        c.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBEARRAY;
        c.Anonymous.TextureCubeArray = D3D12_TEXCUBE_ARRAY_SRV { MostDetailedMip: 1, MipLevels: 3, First2DArrayFace: 6, NumCubes: 2, ResourceMinLODClamp: 0.0 };
        let p = srv(&c).unwrap();
        assert_eq!((p.format, p.mip, p.mips, p.layer, p.layers, p.shape), (Some(10), 1, 3, 6, 2, ViewShape::CubeArray));
        let b = D3D12_SHADER_RESOURCE_VIEW_DESC { ViewDimension: D3D12_SRV_DIMENSION_BUFFER, ..Default::default() };
        assert!(srv(&b).is_none());
    }

    #[test]
    fn unordered_views_of_volumes_name_their_slices() {
        let mut u = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: DXGI_FORMAT_R32_UINT, ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D, ..Default::default() };
        u.Anonymous.Texture3D = D3D12_TEX3D_UAV { MipSlice: 2, FirstWSlice: 0, WSize: u32::MAX };
        let p = uav(&u).unwrap();
        assert_eq!((p.format, p.mip, p.mips, p.layers, p.shape), (Some(42), 2, 1, u32::MAX, ViewShape::D3));
    }
}
