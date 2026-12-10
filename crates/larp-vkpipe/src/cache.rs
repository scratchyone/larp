//! What keeps compiled pipelines across runs: a `VkPipelineCache` file and shader-object
//! binaries, each named for the exact driver that made them, so a driver update starts clean
//! instead of feeding the driver data it rejects.

use std::path::{Path, PathBuf};

use ash::vk;

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// `<dir>/<vendor>-<device>-<driver>-<pipelineCacheUUID>.vkpc`.
pub fn pipeline_cache_path(dir: &Path, p: &vk::PhysicalDeviceProperties) -> PathBuf {
    dir.join(format!("{:04x}-{:04x}-{:08x}-{}.vkpc", p.vendor_id, p.device_id, p.driver_version, hex(&p.pipeline_cache_uuid)))
}

/// Whether `data` starts with a version-one cache header for this device and driver.
pub fn header_matches(data: &[u8], p: &vk::PhysicalDeviceProperties) -> bool {
    let u = |at: usize| data.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    data.len() >= 32
        && u(0).is_some_and(|n| n >= 32)
        && u(4) == Some(1)
        && u(8) == Some(p.vendor_id)
        && u(12) == Some(p.device_id)
        && data[16..32] == p.pipeline_cache_uuid
}

/// A pipeline cache seeded from `path` when its header matches this driver (else empty), and
/// the bytes it was seeded with.
///
/// # Safety
/// `device` must be a live device of the physical device `p` describes.
pub unsafe fn open(device: &ash::Device, p: &vk::PhysicalDeviceProperties, path: &Path) -> Result<(vk::PipelineCache, usize), vk::Result> {
    let data = std::fs::read(path).ok().filter(|d| header_matches(d, p)).unwrap_or_default();
    let cache = unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(&data), None)? };
    Ok((cache, data.len()))
}

/// Writes the cache's data to `path` through a temporary file, so a crash never leaves half a
/// cache behind. Returns the bytes written.
///
/// # Safety
/// `cache` must belong to `device`.
pub unsafe fn save(device: &ash::Device, cache: vk::PipelineCache, path: &Path) -> std::io::Result<usize> {
    let data = unsafe { device.get_pipeline_cache_data(cache) }.map_err(|e| std::io::Error::other(e.to_string()))?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, &data)?;
    std::fs::rename(&tmp, path)?;
    Ok(data.len())
}

/// Shader-object binaries by stage key, in a directory named for `shaderBinaryUUID` and
/// `shaderBinaryVersion`, so binaries from another driver are never offered.
pub struct Binaries {
    dir: PathBuf,
}

impl Binaries {
    pub fn new(root: &Path, p: &vk::PhysicalDeviceShaderObjectPropertiesEXT) -> Binaries {
        Binaries { dir: root.join(format!("so-{}-{}", hex(&p.shader_binary_uuid), p.shader_binary_version)) }
    }
    pub fn get(&self, key: u64) -> Option<Vec<u8>> {
        std::fs::read(self.dir.join(format!("{key:016x}.bin"))).ok()
    }
    pub fn put(&self, key: u64, bytes: &[u8]) -> std::io::Result<()> {
        std::fs::create_dir_all(&self.dir)?;
        let path = self.dir.join(format!("{key:016x}.bin"));
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, bytes)?;
        std::fs::rename(&tmp, path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_checks_vendor_device_and_uuid() {
        let mut p = vk::PhysicalDeviceProperties::default();
        p.vendor_id = 0x10de;
        p.device_id = 0x2c05;
        p.pipeline_cache_uuid = [7; 16];
        let mut d = Vec::new();
        for w in [32u32, 1, 0x10de, 0x2c05] {
            d.extend_from_slice(&w.to_le_bytes());
        }
        d.extend_from_slice(&[7; 16]);
        assert!(header_matches(&d, &p));
        p.pipeline_cache_uuid[0] = 8;
        assert!(!header_matches(&d, &p));
        assert!(!header_matches(&d[..20], &p));
    }
}
