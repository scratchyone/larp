//! Which programs may run on Vulkan, and why the rest stay on D3D12.

use std::fmt;

use larp_spirv::Spirv;

/// Why a dispatch runs on D3D12. Every refusal names one; none is an error.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Fallback {
    /// `LARP_OPT_VK_COMPUTE` is off (the bridge was never opened).
    Disabled,
    /// The bridge could not open Vulkan, or the device lacks what every
    /// program needs (named).
    NoDevice(String),
    /// The D3D12 and Vulkan sides cannot share memory and a fence on this
    /// device (named).
    NoInterop(String),
    /// The host's widest wave is not 32: `larp-shader`'s IR is built for the
    /// host wave the process set, and the SPIR-V path needs 32.
    HostWaveNot32(u32),
    /// `larp-spirv` refused the program (its reason).
    Untranslated(String),
    /// The program samples or writes images: the descriptor heap mapping
    /// (`VK_EXT_descriptor_heap`) is not part of the bridge yet.
    NeedsImageDescriptors,
    /// The program uses lane operations and the device cannot run it in
    /// subgroups of exactly 32.
    NeedsSubgroup32,
    /// The program has instructions lowered approximately; refused unless
    /// the policy allows it.
    Approximate(usize),
    /// Its push constants exceed the device's limit.
    PushConstants { need: u32, limit: u32 },
    /// Its workgroup exceeds the device's limits.
    Workgroup([u32; 3]),
    /// The pipeline is still being made.
    Preparing,
    /// The driver refused the pipeline (its message).
    PipelineFailed(String),
    /// The caller cannot say which title memory the dispatch reaches.
    UnknownFootprint,
    /// Part of what the dispatch reaches has no memory bound in the window.
    NotInWindow,
    /// The dispatch can reach title memory no root argument or named table
    /// entry bounds (the named reason: memory by address, views picked by
    /// index, a view that is no buffer's).
    OpenFootprint(&'static str),
    /// Its user SGPRs cannot be filled from the root arguments
    /// (`crate::layout`).
    Layout(String),
    /// Title memory it reaches could not be put behind the window (shared
    /// heap creation, import or bind failed: named).
    Mirror(String),
}

impl fmt::Display for Fallback {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Disabled => write!(f, "the bridge is off"),
            Self::NoDevice(why) => write!(f, "no Vulkan device: {why}"),
            Self::NoInterop(why) => write!(f, "no D3D12 interop: {why}"),
            Self::HostWaveNot32(n) => write!(f, "the host's widest wave is {n}, not 32"),
            Self::Untranslated(why) => write!(f, "not translated: {why}"),
            Self::NeedsImageDescriptors => {
                write!(f, "uses images (no descriptor heap mapping yet)")
            }
            Self::NeedsSubgroup32 => write!(
                f,
                "uses lane operations, and subgroups of 32 are not available"
            ),
            Self::Approximate(n) => write!(f, "{n} instructions lowered approximately"),
            Self::PushConstants { need, limit } => {
                write!(f, "{need} bytes of push constants, limit {limit}")
            }
            Self::Workgroup(s) => write!(f, "workgroup {s:?} over the device's limits"),
            Self::Preparing => write!(f, "pipeline being made"),
            Self::PipelineFailed(why) => write!(f, "pipeline refused: {why}"),
            Self::UnknownFootprint => write!(f, "the memory it reaches is not known"),
            Self::NotInWindow => write!(f, "reaches memory not bound in the window"),
            Self::OpenFootprint(why) => write!(f, "its footprint is open: {why}"),
            Self::Layout(why) => write!(f, "user SGPRs: {why}"),
            Self::Mirror(why) => write!(f, "no window memory: {why}"),
        }
    }
}

impl Fallback {
    /// A short fixed name, for counters and logs.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::NoDevice(_) => "no-device",
            Self::NoInterop(_) => "no-interop",
            Self::HostWaveNot32(_) => "host-wave",
            Self::Untranslated(_) => "untranslated",
            Self::NeedsImageDescriptors => "images",
            Self::NeedsSubgroup32 => "subgroup-32",
            Self::Approximate(_) => "approximate",
            Self::PushConstants { .. } => "push-constants",
            Self::Workgroup(_) => "workgroup",
            Self::Preparing => "preparing",
            Self::PipelineFailed(_) => "pipeline-failed",
            Self::UnknownFootprint => "unknown-footprint",
            Self::NotInWindow => "not-in-window",
            Self::OpenFootprint(_) => "open-footprint",
            Self::Layout(_) => "layout",
            Self::Mirror(_) => "mirror",
        }
    }
}

/// What the device offers the bridge, read once when it is opened.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceCaps {
    pub name: String,
    /// `VK_MAKE_API_VERSION` of the device.
    pub api_version: u32,
    /// `VkPhysicalDeviceIDProperties::deviceLUID`, when valid.
    pub luid: Option<[u8; 8]>,
    pub buffer_device_address: bool,
    pub timeline_semaphore: bool,
    pub shader_float16: bool,
    pub shader_int64: bool,
    /// Basic, vote, ballot and shuffle subgroup operations in compute.
    pub subgroup_ops: bool,
    /// The device's default subgroup size.
    pub subgroup_size: u32,
    /// `requiredSubgroupSize = 32` with full subgroups is possible in compute.
    pub subgroup32: bool,
    /// Sparse binding and sparse residency for buffers (the window).
    pub sparse_buffer: bool,
    /// `VK_KHR_external_memory_win32` and `VK_KHR_external_semaphore_win32`.
    pub win32_interop: bool,
    pub max_push_constants: u32,
    pub max_workgroup_size: [u32; 3],
    pub max_workgroup_invocations: u32,
    /// The float controls the device supports, which the translation declares.
    pub float_controls: larp_spirv::Options,
}

impl DeviceCaps {
    /// What every program needs, or the first thing missing.
    pub fn baseline(&self) -> Result<(), Fallback> {
        let need = [
            (
                self.api_version >= ash::vk::API_VERSION_1_3,
                "Vulkan 1.3 (SPIR-V 1.6)",
            ),
            (self.buffer_device_address, "bufferDeviceAddress"),
            (self.timeline_semaphore, "timelineSemaphore"),
            (self.shader_float16, "shaderFloat16"),
            (self.shader_int64, "shaderInt64"),
            (
                self.subgroup_ops,
                "basic/vote/ballot/shuffle subgroup operations in compute",
            ),
        ];
        match need.iter().find(|(ok, _)| !ok) {
            Some((_, what)) => Err(Fallback::NoDevice(format!("{} lacks {what}", self.name))),
            None => Ok(()),
        }
    }
}

/// How strict the bridge is about programs whose SPIR-V is known not to
/// match the console exactly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Policy {
    /// Run programs with approximately lowered instructions.
    pub allow_approximations: bool,
    /// Run programs with no subgroup operations at the device's own subgroup
    /// size when it cannot give 32. Off for the game: programs read lane
    /// masks in more places than the subgroup operations `larp-spirv`
    /// counts. For conformance runs on CPU implementations (lavapipe's
    /// subgroups are the host's SIMD width).
    pub any_subgroup_when_lane_free: bool,
}

impl Policy {
    /// `LARP_VK_COMPUTE_LOOSE=1` allows approximate lowering.
    pub fn from_env() -> Self {
        let loose = larp_core::switch::on("LARP_VK_COMPUTE_LOOSE");
        Self {
            allow_approximations: loose,
            any_subgroup_when_lane_free: false,
        }
    }
}

/// How a qualifying program's pipeline is made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Requirements {
    /// Push constant bytes: `va_base`, the two heap addresses, the code address, the user SGPRs.
    pub push_bytes: u32,
    /// Create the stage with `requiredSubgroupSize = 32` and full subgroups.
    pub subgroup32: bool,
    pub local_size: [u32; 3],
}

/// Push constant bytes of a program with `user_sgprs` user SGPRs (at least
/// one slot, as `larp-spirv` declares the array): `va_base`, the view and
/// sampler heaps, the program's code address (`s_getpc_b64`), then the user
/// SGPRs from offset 32.
pub fn push_bytes(user_sgprs: u8) -> u32 {
    32 + 4 * u32::from(user_sgprs.max(1))
}

/// Whether `s` may run on a device with `caps` under `policy`.
pub fn qualify(s: &Spirv, caps: &DeviceCaps, policy: Policy) -> Result<Requirements, Fallback> {
    caps.baseline()?;
    if s.stats.image_ops > 0 || !s.static_samplers.is_empty() {
        return Err(Fallback::NeedsImageDescriptors);
    }
    if s.stats.approximations > 0 && !policy.allow_approximations {
        return Err(Fallback::Approximate(s.stats.approximations));
    }
    let push = push_bytes(s.user_sgprs);
    if push > caps.max_push_constants {
        return Err(Fallback::PushConstants {
            need: push,
            limit: caps.max_push_constants,
        });
    }
    let l = s.local_size;
    let invocations = u64::from(l[0]) * u64::from(l[1]) * u64::from(l[2]);
    if (0..3).any(|k| l[k] > caps.max_workgroup_size[k])
        || invocations > u64::from(caps.max_workgroup_invocations)
    {
        return Err(Fallback::Workgroup(l));
    }
    // A console wave is 32 lanes. Whatever reads lanes (subgroup operations,
    // the lane index in masks) needs subgroups of exactly 32. A device whose
    // own subgroup is 32 gives that without asking.
    let subgroup32 = if caps.subgroup32 {
        true
    } else if caps.subgroup_size == 32
        || (policy.any_subgroup_when_lane_free && s.stats.subgroup_ops == 0)
    {
        false
    } else {
        return Err(Fallback::NeedsSubgroup32);
    };
    // Full subgroups need the workgroup's width to be a multiple of 32.
    if subgroup32 && !l[0].is_multiple_of(32) {
        return Err(Fallback::Workgroup(l));
    }
    Ok(Requirements {
        push_bytes: push,
        subgroup32,
        local_size: l,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use larp_spirv::Stats;

    pub(crate) fn caps() -> DeviceCaps {
        DeviceCaps {
            name: "test".into(),
            api_version: ash::vk::API_VERSION_1_3,
            luid: None,
            buffer_device_address: true,
            timeline_semaphore: true,
            shader_float16: true,
            shader_int64: true,
            subgroup_ops: true,
            subgroup_size: 32,
            subgroup32: true,
            sparse_buffer: true,
            win32_interop: true,
            max_push_constants: 256,
            max_workgroup_size: [1024, 1024, 64],
            max_workgroup_invocations: 1024,
            float_controls: larp_spirv::Options::default(),
        }
    }

    pub(crate) fn spirv(local: [u32; 3], user_sgprs: u8, stats: Stats) -> Spirv {
        Spirv {
            words: vec![0x0723_0203],
            local_size: local,
            user_sgprs,
            static_samplers: vec![],
            stats,
        }
    }

    #[test]
    fn a_plain_program_qualifies_with_its_push_constants() {
        let r = qualify(
            &spirv([64, 1, 1], 4, Stats::default()),
            &caps(),
            Policy::default(),
        )
        .unwrap();
        assert_eq!(r.push_bytes, 32 + 16);
        assert!(r.subgroup32);
        assert_eq!(push_bytes(0), 36, "one slot even without user SGPRs");
    }

    #[test]
    fn each_unmet_need_names_its_fallback() {
        let p = Policy::default();
        let stats = |f: fn(&mut Stats)| {
            let mut s = Stats::default();
            f(&mut s);
            s
        };
        let images = spirv([64, 1, 1], 2, stats(|s| s.image_ops = 3));
        assert_eq!(
            qualify(&images, &caps(), p),
            Err(Fallback::NeedsImageDescriptors)
        );
        let mut sampled = spirv([64, 1, 1], 2, Stats::default());
        sampled.static_samplers.push([0; 4]);
        assert_eq!(
            qualify(&sampled, &caps(), p),
            Err(Fallback::NeedsImageDescriptors)
        );
        // Stage 2 keeps the declared float mode: mode writes alone refuse nothing.
        let mode = spirv([64, 1, 1], 2, stats(|s| s.mode_writes = 2));
        assert!(qualify(&mode, &caps(), p).is_ok());
        let loose = Policy {
            allow_approximations: true,
            ..Policy::default()
        };
        let approx = spirv([64, 1, 1], 2, stats(|s| s.approximations = 1));
        assert_eq!(qualify(&approx, &caps(), p), Err(Fallback::Approximate(1)));
        assert!(qualify(&approx, &caps(), loose).is_ok());
        let mut small = caps();
        small.max_push_constants = 128;
        let many = spirv([64, 1, 1], 40, Stats::default());
        assert_eq!(
            qualify(&many, &small, p),
            Err(Fallback::PushConstants {
                need: 192,
                limit: 128
            })
        );
        let wide = spirv([2048, 1, 1], 0, Stats::default());
        assert_eq!(
            qualify(&wide, &caps(), p),
            Err(Fallback::Workgroup([2048, 1, 1]))
        );
        let odd = spirv([16, 4, 1], 0, Stats::default());
        assert_eq!(
            qualify(&odd, &caps(), p),
            Err(Fallback::Workgroup([16, 4, 1]))
        );
    }

    #[test]
    fn subgroups_of_32_are_required_or_native() {
        let s = spirv([64, 1, 1], 1, Stats::default());
        let mut native32 = caps();
        native32.subgroup32 = false;
        let r = qualify(&s, &native32, Policy::default()).unwrap();
        assert!(
            !r.subgroup32,
            "a device whose subgroup is 32 needs no request"
        );
        let mut eight = native32.clone();
        eight.subgroup_size = 8;
        assert_eq!(
            qualify(&s, &eight, Policy::default()),
            Err(Fallback::NeedsSubgroup32)
        );
        let conformance = Policy {
            any_subgroup_when_lane_free: true,
            ..Policy::default()
        };
        assert!(
            qualify(&s, &eight, conformance).is_ok(),
            "lane-free, conformance runs only"
        );
        let lanes = Stats {
            subgroup_ops: 1,
            ..Default::default()
        };
        let reads = spirv([64, 1, 1], 1, lanes);
        assert_eq!(
            qualify(&reads, &eight, conformance),
            Err(Fallback::NeedsSubgroup32)
        );
    }

    #[test]
    fn a_device_without_the_basics_refuses_everything() {
        let s = spirv([64, 1, 1], 1, Stats::default());
        for f in [
            (|c: &mut DeviceCaps| c.buffer_device_address = false) as fn(&mut DeviceCaps),
            |c| c.timeline_semaphore = false,
            |c| c.shader_float16 = false,
            |c| c.shader_int64 = false,
            |c| c.subgroup_ops = false,
            |c| c.api_version = ash::vk::API_VERSION_1_2,
        ] {
            let mut c = caps();
            f(&mut c);
            assert!(matches!(
                qualify(&s, &c, Policy::default()),
                Err(Fallback::NoDevice(_))
            ));
        }
    }
}
