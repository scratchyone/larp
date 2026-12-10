use ash::vk;

use crate::clear::{self, Value};
use crate::footprint::{self, Desc};
use crate::image::{self, Dim, ImageAsk, flags};
use crate::resolve::{self, How, Mode};
use crate::table::{self, Kind, Num, Swizzle};
use crate::view::{self, Shape, ViewAsk, ViewKind};

/// Every feature: what a desktop GPU reports for ordinary colour formats.
fn all(_: vk::Format) -> vk::FormatFeatureFlags {
    vk::FormatFeatureFlags::from_raw(0x7fff_ffff)
}

/// No storage or attachment on the 16-bit packed and shared-exponent formats
/// (NVIDIA's D3D12 answer for B5G5R5A1, B4G4R4A4 and R9G9B9E5, larp-gpu
/// `resource::target_format`).
fn nv_like(f: vk::Format) -> vk::FormatFeatureFlags {
    let mut x = all(f);
    if matches!(
        f,
        vk::Format::A1R5G5B5_UNORM_PACK16
            | vk::Format::A4R4G4B4_UNORM_PACK16
            | vk::Format::E5B9G9R9_UFLOAT_PACK32
    ) {
        x &= !(vk::FormatFeatureFlags::STORAGE_IMAGE | vk::FormatFeatureFlags::COLOR_ATTACHMENT);
    }
    x
}

#[test]
fn every_family_member_has_its_familys_texel_size() {
    for f in 1..=191 {
        let Some(i) = table::info(f) else { continue };
        let fam = table::family(f);
        let Some(t) = table::info(fam) else { continue };
        assert_eq!(
            (i.bytes, i.block),
            (t.bytes, t.block),
            "{} vs {}",
            i.name,
            t.name
        );
    }
}

#[test]
fn layouts_vulkan_names_from_the_top_bit_match_dxgi_from_the_bottom() {
    let pairs = [
        (67, vk::Format::E5B9G9R9_UFLOAT_PACK32),
        (26, vk::Format::B10G11R11_UFLOAT_PACK32),
        (24, vk::Format::A2B10G10R10_UNORM_PACK32),
        (85, vk::Format::R5G6B5_UNORM_PACK16),
        (86, vk::Format::A1R5G5B5_UNORM_PACK16),
        (115, vk::Format::A4R4G4B4_UNORM_PACK16),
        (191, vk::Format::R4G4B4A4_UNORM_PACK16),
    ];
    for (d, v) in pairs {
        assert_eq!(table::info(d).unwrap().vk, v);
    }
    // Formats Vulkan has no layout for are absent, never approximated.
    for d in [66, 68, 69, 89, 103, 116, 117, 189, 190] {
        assert!(table::info(d).is_none(), "{d}");
    }
}

#[test]
fn console_depth_formats_take_the_d3d12_paths_stand_in() {
    assert_eq!(image::host_format(118), 45);
    assert_eq!(image::host_format(119), 46);
    assert_eq!(image::host_format(120), 47);
    assert_eq!(image::host_format(67), 67);
}

#[test]
fn stand_ins_follow_the_device_answer() {
    assert_eq!(image::stand_in(86, &nv_like), Some(28));
    assert_eq!(image::stand_in(115, &nv_like), Some(28));
    assert_eq!(image::stand_in(67, &nv_like), Some(10));
    assert_eq!(image::stand_in(86, &all), None);
    assert_eq!(image::stand_in(28, &nv_like), None);
}

fn ask(format: u32, flags: u32, casts: &[u32]) -> ImageAsk<'_> {
    ImageAsk {
        format,
        dim: Dim::D2,
        cube: false,
        width: 64,
        height: 32,
        depth_or_layers: 1,
        mips: 1,
        samples: 1,
        flags,
        casts,
    }
}

#[test]
fn r32_uint_written_and_read_as_r9g9b9e5_is_one_mutable_image() {
    let p = image::plan(&ask(42, flags::UNORDERED_ACCESS, &[67]), &nv_like).unwrap();
    assert_eq!(p.format, vk::Format::R32_UINT);
    assert!(p.flags.contains(vk::ImageCreateFlags::MUTABLE_FORMAT));
    assert_eq!(
        p.view_formats,
        vec![vk::Format::R32_UINT, vk::Format::E5B9G9R9_UFLOAT_PACK32]
    );
    // R32_UINT itself can be sampled and stored: no extended usage.
    assert!(!p.flags.contains(vk::ImageCreateFlags::EXTENDED_USAGE));
    assert!(
        p.usage
            .contains(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED)
    );
}

#[test]
fn an_image_whose_format_cant_be_stored_needs_extended_usage() {
    // An sRGB UAV-castable texture: sRGB has no storage, its UNORM twin does.
    let no_srgb_storage = |f: vk::Format| {
        let mut x = all(f);
        if f == vk::Format::R8G8B8A8_SRGB {
            x &= !vk::FormatFeatureFlags::STORAGE_IMAGE;
        }
        x
    };
    let p = image::plan(&ask(29, flags::UNORDERED_ACCESS, &[28]), &no_srgb_storage).unwrap();
    assert!(
        p.flags
            .contains(vk::ImageCreateFlags::EXTENDED_USAGE | vk::ImageCreateFlags::MUTABLE_FORMAT)
    );
    // R9G9B9E5 as a UAV: stored only through its R32_UINT twin.
    let e5 = |f: vk::Format| {
        if f == vk::Format::E5B9G9R9_UFLOAT_PACK32 {
            vk::FormatFeatureFlags::SAMPLED_IMAGE
                | vk::FormatFeatureFlags::TRANSFER_SRC
                | vk::FormatFeatureFlags::TRANSFER_DST
        } else {
            all(f)
        }
    };
    let p = image::plan(&ask(67, flags::UNORDERED_ACCESS, &[]), &e5).unwrap();
    assert!(p.flags.contains(vk::ImageCreateFlags::EXTENDED_USAGE));
    assert_eq!(
        p.view_formats,
        vec![vk::Format::E5B9G9R9_UFLOAT_PACK32, vk::Format::R32_UINT]
    );
    // A usage nothing in the list has is refused (it needs a stand-in).
    let bc = |f: vk::Format| {
        if f == vk::Format::BC1_RGBA_UNORM_BLOCK {
            vk::FormatFeatureFlags::SAMPLED_IMAGE
                | vk::FormatFeatureFlags::TRANSFER_SRC
                | vk::FormatFeatureFlags::TRANSFER_DST
        } else {
            all(f)
        }
    };
    assert!(matches!(
        image::plan(&ask(71, flags::RENDER_TARGET, &[]), &bc),
        Err(image::PlanError::Unsupported { .. })
    ));
}

#[test]
fn typeless_lists_its_family_and_depth_targets_become_depth() {
    let p = image::plan(&ask(27, flags::UNORDERED_ACCESS, &[]), &all).unwrap();
    for f in [
        vk::Format::R8G8B8A8_UNORM,
        vk::Format::R8G8B8A8_SRGB,
        vk::Format::R8G8B8A8_UINT,
        vk::Format::R8G8B8A8_SNORM,
        vk::Format::R8G8B8A8_SINT,
    ] {
        assert!(p.view_formats.contains(&f), "{f:?}");
    }
    let d = image::plan(&ask(39, flags::DEPTH_STENCIL, &[]), &all).unwrap();
    assert_eq!((d.format, d.dxgi), (vk::Format::D32_SFLOAT, 40));
    assert!(d.view_formats.is_empty());
    assert!(
        d.usage
            .contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED)
    );
    let ds = image::plan(
        &ask(44, flags::DEPTH_STENCIL | flags::DENY_SHADER_RESOURCE, &[]),
        &all,
    )
    .unwrap();
    assert_eq!(ds.format, vk::Format::D24_UNORM_S8_UINT);
    assert!(!ds.usage.contains(vk::ImageUsageFlags::SAMPLED));
}

#[test]
fn a_float_uav_carries_its_uint_twin_for_exact_uint_clears() {
    let p = image::plan(&ask(26, flags::UNORDERED_ACCESS, &[]), &all).unwrap();
    assert_eq!(
        p.view_formats,
        vec![vk::Format::B10G11R11_UFLOAT_PACK32, vk::Format::R32_UINT]
    );
    let p = image::plan(&ask(10, flags::UNORDERED_ACCESS, &[]), &all).unwrap();
    assert_eq!(
        p.view_formats,
        vec![
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Format::R16G16B16A16_UINT
        ]
    );
}

#[test]
fn casts_across_texel_sizes_are_refused() {
    assert!(matches!(
        image::plan(&ask(42, flags::UNORDERED_ACCESS, &[10]), &all),
        Err(image::PlanError::Incompatible { .. })
    ));
}

fn vask(resource: u32, format: u32, kind: ViewKind, shape: Shape) -> ViewAsk {
    ViewAsk {
        resource,
        format,
        kind,
        shape,
        mip: 0,
        mips: 1,
        layer: 0,
        layers: 1,
    }
}

#[test]
fn one_view_of_the_t_sharp_type_per_slot_abi_v3() {
    let v = view::plan(&vask(28, 0, ViewKind::Srv, Shape::D2)).unwrap();
    assert_eq!(v.len(), 1);
    assert_eq!(
        (v[0].binding, v[0].view_type),
        (Some(0), vk::ImageViewType::TYPE_2D)
    );
    let a = view::plan(&vask(28, 0, ViewKind::Srv, Shape::D2Array)).unwrap();
    assert_eq!(
        (a.len(), a[0].view_type),
        (1, vk::ImageViewType::TYPE_2D_ARRAY)
    );

    // A UAV: its sampled view in binding 0 and its storage view in binding 1,
    // both one mip, integer formats in the same aliased bindings.
    let u = view::plan(&vask(42, 0, ViewKind::Uav, Shape::D2)).unwrap();
    let b: Vec<_> = u.iter().map(|v| (v.binding, v.usage, v.mips)).collect();
    assert_eq!(
        b,
        vec![
            (Some(0), vk::ImageUsageFlags::SAMPLED, 1),
            (Some(1), vk::ImageUsageFlags::STORAGE, 1)
        ]
    );

    let s = view::plan(&vask(40, 41, ViewKind::Srv, Shape::D3)).unwrap();
    assert_eq!(
        (s[0].binding, s[0].view_type),
        (Some(0), vk::ImageViewType::TYPE_3D)
    );
    assert_eq!(s[0].aspect, vk::ImageAspectFlags::DEPTH);
    assert_eq!(s[0].format, vk::Format::D32_SFLOAT);

    let c = view::plan(&ViewAsk {
        layer: 1,
        layers: 2,
        ..vask(28, 0, ViewKind::Srv, Shape::CubeArray)
    })
    .unwrap();
    assert_eq!(
        (c[0].view_type, c[0].layer, c[0].layers),
        (vk::ImageViewType::TYPE_2D_ARRAY, 6, 12)
    );

    let ms = view::plan(&vask(28, 0, ViewKind::Srv, Shape::D2Ms)).unwrap();
    assert_eq!(ms[0].binding, None);
}

#[test]
fn stencil_views_read_the_stencil_in_green_as_uint() {
    for (res, view) in [(45, 47), (20, 22), (44, 47)] {
        let v = view::plan(&vask(res, view, ViewKind::Srv, Shape::D2)).unwrap();
        assert_eq!(v[0].aspect, vk::ImageAspectFlags::STENCIL);
        assert_eq!(v[0].swizzle, Swizzle::StencilInGreen);
        assert_eq!(v[0].binding, Some(0));
        let m = v[0].swizzle.mapping();
        assert_eq!(
            (m.r, m.g, m.b, m.a),
            (
                vk::ComponentSwizzle::ZERO,
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::ZERO,
                vk::ComponentSwizzle::ONE
            )
        );
    }
    let d = view::plan(&vask(45, 46, ViewKind::Srv, Shape::D2)).unwrap();
    assert_eq!(
        (d[0].aspect, d[0].binding),
        (vk::ImageAspectFlags::DEPTH, Some(0))
    );
    // A colour format of a depth texture is no view.
    assert!(view::plan(&vask(45, 28, ViewKind::Srv, Shape::D2)).is_err());
    // The DSV names both planes.
    let dsv = view::plan(&vask(45, 0, ViewKind::Dsv, Shape::D2)).unwrap();
    assert_eq!(
        dsv[0].aspect,
        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
    );
}

#[test]
fn bgrx_reads_one_alpha_but_stores_without_a_swizzle() {
    let u = view::plan(&vask(88, 0, ViewKind::Uav, Shape::D2)).unwrap();
    assert_eq!(u[0].swizzle, Swizzle::OneAlpha);
    assert!(
        u.iter()
            .filter(|v| v.usage == vk::ImageUsageFlags::STORAGE)
            .all(|v| v.swizzle == Swizzle::Identity)
    );
}

#[test]
fn numeric_types() {
    assert_eq!(table::info(30).unwrap().num(), Num::Uint);
    assert_eq!(table::info(32).unwrap().num(), Num::Sint);
    assert_eq!(table::info(47).unwrap().num(), Num::Uint);
    assert_eq!(table::info(41).unwrap().num(), Num::Float);
    assert_eq!(table::info(39).unwrap().kind, Kind::Typeless);
}

#[test]
fn uint_uav_clears_write_raw_low_bits() {
    let b = |c: clear::Clear| clear::bits(&c.value);
    // R11G11B10, as vkd3d-proton packs it.
    let c = clear::uav(26, Value::Uint([0xfff, 1, 0x7ff, 9])).unwrap();
    assert_eq!(
        (c.format, b(c)),
        (42, [0x7ff | 1 << 11 | 0x3ff << 22, 0, 0, 0])
    );
    // B5G6R5: red in the top five bits.
    let c = clear::uav(85, Value::Uint([31, 0, 0, 0])).unwrap();
    assert_eq!((c.format, b(c)), (57, [0xf800, 0, 0, 0]));
    // B8G8R8A8: B in the low byte.
    let c = clear::uav(87, Value::Uint([0x11, 0x22, 0x33, 0x44])).unwrap();
    assert_eq!(b(c), [0x4411_2233, 0, 0, 0]);
    // Per-channel twins, masked.
    let c = clear::uav(28, Value::Uint([0x1ff, 2, 3, 4])).unwrap();
    assert_eq!((c.format, b(c)), (30, [0xff, 2, 3, 4]));
    let c = clear::uav(41, Value::Uint([0x3f80_0000, 7, 7, 7])).unwrap();
    assert_eq!((c.format, b(c)[0]), (42, 0x3f80_0000));
    let c = clear::uav(24, Value::Uint([0x7ff, 0, 0, 7])).unwrap();
    assert_eq!((c.format, b(c)), (25, [0x3ff, 0, 0, 3]));
}

#[test]
fn integer_render_target_clears_saturate_and_truncate() {
    let c = clear::rtv(30, [300.5, 3.9, -1.0, f32::NAN]).unwrap();
    assert_eq!(clear::bits(&c.value), [255, 3, 0, 0]);
    let c = clear::rtv(32, [-300.0, 127.9, f32::NAN, 1e10]).unwrap();
    assert_eq!(clear::bits(&c.value).map(|x| x as i32), [-128, 127, 0, 127]);
    let c = clear::rtv(42, [5e9, 1.0, 0.0, 0.0]).unwrap();
    assert_eq!(clear::bits(&c.value)[0], u32::MAX);
    let c = clear::rtv(28, [0.5, 0.25, 1.0, 0.0]).unwrap();
    assert_eq!(
        clear::bits(&c.value),
        [0.5f32.to_bits(), 0.25f32.to_bits(), 1.0f32.to_bits(), 0]
    );
}

#[test]
fn footprints_follow_d3d12() {
    // vkd3d-proton's planar test shape: 130x119, 2 layers, 3 mips, D24S8.
    let d = Desc {
        format: 45,
        dim3: false,
        width: 130,
        height: 119,
        depth_or_layers: 2,
        mips: 3,
    };
    let (f, total) = footprint::copyable(&d, 0, 12, 0).unwrap();
    // Depth plane, mip 0: 520 bytes a row, pitch aligned to 512 (two planes).
    assert_eq!(
        (
            f[0].format,
            f[0].row_pitch,
            f[0].rows,
            f[0].row_bytes,
            f[0].offset
        ),
        (39, 1024, 119, 520, 0)
    );
    let s0 = 118 * 1024 + 520;
    assert_eq!(f[1].offset, (s0 as u64).div_ceil(512) * 512);
    // Stencil plane starts at subresource 6, one byte a texel.
    assert_eq!(
        (f[6].plane, f[6].format, f[6].row_bytes, f[6].row_pitch),
        (1, 60, 130, 512)
    );
    let last = f[11];
    assert_eq!(
        total,
        last.offset + u64::from(last.rows - 1) * u64::from(last.row_pitch) + last.row_bytes
    );

    // BC1 3x2: one block, 8 bytes; a 256-byte pitch; the base is not aligned.
    let d = Desc {
        format: 71,
        dim3: false,
        width: 3,
        height: 2,
        depth_or_layers: 1,
        mips: 1,
    };
    let (f, total) = footprint::copyable(&d, 0, 1, 30).unwrap();
    assert_eq!(
        (
            f[0].offset,
            f[0].width,
            f[0].height,
            f[0].row_pitch,
            f[0].rows,
            f[0].row_bytes,
            total
        ),
        (30, 4, 4, 256, 1, 8, 8)
    );

    // A volume: 8 slices of 7 * 256 + 32 bytes, each but the last padded
    // to 2048: 16160 bytes, the next mip at 16384.
    let d = Desc {
        format: 28,
        dim3: true,
        width: 8,
        height: 8,
        depth_or_layers: 8,
        mips: 4,
    };
    let (f, total) = footprint::copyable(&d, 0, 4, 0).unwrap();
    assert_eq!((f[0].depth, f[1].depth, f[1].offset), (8, 4, 16384));
    assert_eq!(total, f[3].offset + 4);
    // Out of range.
    assert!(footprint::copyable(&d, 3, 2, 0).is_none());
}

#[test]
fn footprint_copies_in_vulkan_units() {
    let d = Desc {
        format: 71,
        dim3: false,
        width: 64,
        height: 64,
        depth_or_layers: 1,
        mips: 1,
    };
    let (f, _) = footprint::copyable(&d, 0, 1, 0).unwrap();
    let r = footprint::regions(&d, &f[0], (0, 0, 0), (64, 64, 1)).unwrap();
    // 16 blocks of 8 bytes in a 256-byte pitch: 32 blocks, 128 texels a row.
    assert_eq!(
        (r.len(), r[0].buffer_row_length, r[0].buffer_image_height),
        (1, 128, 64)
    );
    // R32G32B32: a 256-byte pitch is no whole number of texels: row by row.
    let d = Desc {
        format: 6,
        dim3: false,
        width: 5,
        height: 3,
        depth_or_layers: 1,
        mips: 1,
    };
    let (f, _) = footprint::copyable(&d, 0, 1, 0).unwrap();
    let r = footprint::regions(&d, &f[0], (0, 0, 0), (5, 3, 1)).unwrap();
    assert_eq!(r.len(), 3);
    assert_eq!(r[2].buffer_offset, 512);
    // The stencil plane copies the stencil aspect.
    let d = Desc {
        format: 45,
        dim3: false,
        width: 4,
        height: 4,
        depth_or_layers: 1,
        mips: 1,
    };
    let (f, _) = footprint::copyable(&d, 0, 2, 0).unwrap();
    let r = footprint::regions(&d, &f[1], (0, 0, 0), (4, 4, 1)).unwrap();
    assert_eq!(
        (r[0].image_subresource.aspect_mask, r[0].buffer_row_length),
        (vk::ImageAspectFlags::STENCIL, 512)
    );
}

#[test]
fn resolves() {
    assert_eq!(resolve::how(28, 0, Mode::Average), How::ResolveImage);
    assert_eq!(
        resolve::how(27, 29, Mode::Average),
        How::Attachment(vk::ResolveModeFlags::AVERAGE)
    );
    assert_eq!(
        resolve::how(40, 0, Mode::Min),
        How::Attachment(vk::ResolveModeFlags::MIN)
    );
    assert_eq!(resolve::how(40, 0, Mode::Average), How::Shader);
    assert_eq!(resolve::how(30, 0, Mode::Average), How::Invalid);
    assert_eq!(resolve::how(28, 0, Mode::Decompress), How::Nothing);
}
