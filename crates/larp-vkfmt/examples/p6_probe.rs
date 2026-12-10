//! The card facts lane P6's decisions rest on, for the windy batch: no
//! window, no files, about a second. `cargo run -p larp-vkfmt --example p6_probe`.
//!
//! - which stand-ins the D3D12 path's rule picks on this device (B5G5R5A1,
//!   B4G4R4A4 and R9G9B9E5 rendered to and written), to compare with the
//!   D3D12 answer larp logs ("formats: the host does not render to this one");
//! - formats the table maps but the device lacks (D24S8, A8, D16S8, BC);
//! - every image plan made as an image (format lists, EXTENDED_USAGE).

use ash::vk;
use larp_vkfmt::{image, table};

fn main() {
    // SAFETY: plain Vulkan queries on a device made and dropped here.
    unsafe {
        let entry = ash::Entry::load().expect("no Vulkan loader");
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = entry
            .create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )
            .expect("instance");
        let devices = instance.enumerate_physical_devices().expect("devices");
        let pdev = devices
            .iter()
            .copied()
            .find(|&d| {
                instance.get_physical_device_properties(d).device_type
                    == vk::PhysicalDeviceType::DISCRETE_GPU
            })
            .or_else(|| devices.first().copied())
            .expect("no device");
        let props = instance.get_physical_device_properties(pdev);
        let name = std::ffi::CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy();
        println!(
            "device {name} driver {:#x} api {:#x}",
            props.driver_version, props.api_version
        );
        let features = |f: vk::Format| {
            instance
                .get_physical_device_format_properties(pdev, f)
                .optimal_tiling_features
        };
        let has = |f: vk::Format, want: vk::FormatFeatureFlags| features(f).contains(want);

        for (from, to) in image::STAND_INS {
            let i = table::info(from).unwrap();
            let rt = has(i.vk, vk::FormatFeatureFlags::COLOR_ATTACHMENT);
            let st = has(i.vk, vk::FormatFeatureFlags::STORAGE_IMAGE);
            let pick = image::stand_in(from, &features);
            println!(
                "stand-in {} ({from}): attachment {rt} storage {st} -> {}",
                i.name,
                pick.map_or("own format".to_string(), |_| format!("{to} stands in"))
            );
        }
        let ds = vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT;
        for (what, f, want) in [
            (
                "D24_UNORM_S8_UINT depth target",
                vk::Format::D24_UNORM_S8_UINT,
                ds,
            ),
            (
                "D24_UNORM_S8_UINT sampled",
                vk::Format::D24_UNORM_S8_UINT,
                vk::FormatFeatureFlags::SAMPLED_IMAGE,
            ),
            (
                "D32_SFLOAT_S8_UINT depth target",
                vk::Format::D32_SFLOAT_S8_UINT,
                ds,
            ),
            (
                "D16_UNORM_S8_UINT depth target (unused: D24S8 stands in, as on D3D12)",
                vk::Format::D16_UNORM_S8_UINT,
                ds,
            ),
            (
                "A8_UNORM_KHR sampled",
                vk::Format::A8_UNORM_KHR,
                vk::FormatFeatureFlags::SAMPLED_IMAGE,
            ),
            (
                "A8_UNORM_KHR attachment",
                vk::Format::A8_UNORM_KHR,
                vk::FormatFeatureFlags::COLOR_ATTACHMENT,
            ),
            (
                "BC7 sampled",
                vk::Format::BC7_UNORM_BLOCK,
                vk::FormatFeatureFlags::SAMPLED_IMAGE,
            ),
            (
                "E5B9G9R9 sampled",
                vk::Format::E5B9G9R9_UFLOAT_PACK32,
                vk::FormatFeatureFlags::SAMPLED_IMAGE,
            ),
            (
                "B10G11R11 storage",
                vk::Format::B10G11R11_UFLOAT_PACK32,
                vk::FormatFeatureFlags::STORAGE_IMAGE,
            ),
            (
                "R8G8B8A8_SRGB storage",
                vk::Format::R8G8B8A8_SRGB,
                vk::FormatFeatureFlags::STORAGE_IMAGE,
            ),
        ] {
            println!("format {what}: {}", has(f, want));
        }

        let (mut made, mut extended, mut refused) = (0, 0, Vec::new());
        for format in 1..=191u32 {
            let Some(info) = table::info(format) else {
                continue;
            };
            for flags in [
                0,
                image::flags::RENDER_TARGET,
                image::flags::UNORDERED_ACCESS,
                image::flags::DEPTH_STENCIL,
            ] {
                let ask = image::ImageAsk {
                    format,
                    dim: image::Dim::D2,
                    cube: false,
                    width: 64,
                    height: 64,
                    depth_or_layers: 1,
                    mips: 1,
                    samples: 1,
                    flags,
                    casts: &[],
                };
                let Ok(plan) = image::plan(&ask, &features) else {
                    continue;
                };
                let mut list =
                    vk::ImageFormatListCreateInfo::default().view_formats(&plan.view_formats);
                let mut q = vk::PhysicalDeviceImageFormatInfo2::default()
                    .format(plan.format)
                    .ty(plan.image_type)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(plan.usage)
                    .flags(plan.flags);
                if !plan.view_formats.is_empty() {
                    q = q.push_next(&mut list);
                }
                let mut out = vk::ImageFormatProperties2::default();
                match instance.get_physical_device_image_format_properties2(pdev, &q, &mut out) {
                    Ok(()) => made += 1,
                    Err(_) if plan.flags.contains(vk::ImageCreateFlags::EXTENDED_USAGE) => {
                        extended += 1
                    }
                    Err(e) => refused.push(format!("{} flags {flags:#x}: {e:?}", info.name)),
                }
            }
        }
        println!(
            "plans: {made} accepted, {extended} extended-usage not accepted by the query, {} refused",
            refused.len()
        );
        for r in refused {
            println!("  refused {r}");
        }
        instance.destroy_instance(None);
    }
}
