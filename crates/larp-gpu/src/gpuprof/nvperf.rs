//! Hardware counters for the one-frame capture (`LARP_GPU_PROFILE_COUNTERS=1`):
//! NVIDIA's Nsight Perf SDK D3D12 range profiler, in process.
//!
//! When a capture is armed, a profiling session starts on the direct
//! queue with one pass of a single-pass metric group: [`WANTED`] is packed
//! into as few single-pass groups as the card allows ([`pack`]), and each
//! capture takes the next group in turn. The captured frame's marks
//! (`crate::cardzones`) then also push a range on their list, named
//! `L<list>.<mark> <mark name>`, popped at the next mark or the list's
//! close; the next present ends the pass. While the capture settles the
//! counters are decoded, and when it is written each stretch gets the
//! values of its range (`counters`) beside its timestamps, with
//! [`Meta`] for the whole capture.
//!
//! Only the direct queue is profiled: NVIDIA's profiler takes one queue
//! per session, and ranges pushed on lists that run on another queue are
//! ignored by it. Counters are device-wide, so a range on the direct
//! queue also counts async compute work running beside it.
//!
//! The SDK's runtime (`nvperf_grfx_host.dll`) is NVIDIA's and is not
//! shipped: it is loaded from `LARP_NVPERF_DLL` (the file or its folder),
//! else the newest `C:\larp\tools\nsys\*\target-windows-x64\` (Nsight
//! Systems' copy). If it is missing or anything fails, one line says why
//! and the capture is the usual timestamps only. Off, nothing is loaded
//! and a mark reads one flag ([`counting`]).

mod ffi;

use std::collections::HashMap;
use std::ffi::{CStr, CString, OsString, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{ID3D12CommandQueue, ID3D12Device, ID3D12GraphicsCommandList};
use windows::core::Interface;

use ffi::*;

/// A metric asked for, and what stands in for it when it alone needs more
/// than one pass (each part packed on its own).
pub(crate) struct Want {
    pub(crate) name: &'static str,
    pub(crate) parts: &'static [&'static str],
}

/// In every group, so each capture has a duration to scale by.
pub(crate) const ANCHOR: &str = "gpu__time_duration.sum";

const fn want(name: &'static str) -> Want {
    Want { name, parts: &[] }
}

/// The metrics asked for, most wanted first. They are packed into as few
/// single-pass groups as the card allows ([`pack`]); each capture takes the
/// next group.
pub(crate) const WANTED: &[Want] = &[
    want(ANCHOR),
    Want {
        name: "sm__throughput.avg.pct_of_peak_sustained_elapsed",
        parts: &[
            "sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed",
            "sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_elapsed",
            "sm__inst_executed_pipe_fmaheavy.avg.pct_of_peak_sustained_elapsed",
            "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_elapsed",
            "sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed",
        ],
    },
    want("sm__inst_executed.sum"),
    want("sm__inst_executed.avg.pct_of_peak_sustained_elapsed"),
    Want {
        name: "l1tex__throughput.avg.pct_of_peak_sustained_elapsed",
        parts: &[
            "l1tex__t_sectors.avg.pct_of_peak_sustained_elapsed",
            "l1tex__data_pipe_lsu_wavefronts.avg.pct_of_peak_sustained_elapsed",
            "l1tex__f_wavefronts.avg.pct_of_peak_sustained_elapsed",
        ],
    },
    Want {
        name: "lts__throughput.avg.pct_of_peak_sustained_elapsed",
        parts: &["lts__t_sectors.avg.pct_of_peak_sustained_elapsed"],
    },
    want("dram__throughput.avg.pct_of_peak_sustained_elapsed"),
    want("sm__warps_active.avg.pct_of_peak_sustained_active"),
    want("sm__warps_launched.sum"),
    want("sm__threads_launched.sum"),
    want("pda__throughput.avg.pct_of_peak_sustained_elapsed"),
    want("vaf__throughput.avg.pct_of_peak_sustained_elapsed"),
    want("pes__throughput.avg.pct_of_peak_sustained_elapsed"),
    want("vpc__throughput.avg.pct_of_peak_sustained_elapsed"),
    want("raster__throughput.avg.pct_of_peak_sustained_elapsed"),
    want("zrop__throughput.avg.pct_of_peak_sustained_elapsed"),
    want("crop__throughput.avg.pct_of_peak_sustained_elapsed"),
    want("prop__throughput.avg.pct_of_peak_sustained_elapsed"),
    want("sm__inst_executed_pipe_uniform.sum"),
    Want {
        name: "smsp__thread_inst_executed_per_inst_executed.ratio",
        parts: &["smsp__thread_inst_executed.sum", "smsp__inst_executed.sum"],
    },
];

/// [`WANTED`] packed: the single-pass groups (each led by [`ANCHOR`]),
/// and what was left out or replaced, with why.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Packing {
    pub(crate) groups: Vec<Vec<String>>,
    pub(crate) left_out: Vec<(String, String)>,
}

/// Packs `wanted` into single-pass groups, asking `passes` how many passes
/// a set of metrics needs (an error: the card cannot take it). A metric
/// that needs more than one pass even beside [`ANCHOR`] alone is replaced
/// by its parts; the rest go first-fit into the groups, in order.
pub(crate) fn pack(
    wanted: &[Want],
    passes: &mut dyn FnMut(&[String]) -> Result<usize, String>,
) -> Result<Packing, String> {
    let anchor = vec![ANCHOR.to_owned()];
    match passes(&anchor) {
        Ok(1) => {}
        Ok(n) => return Err(format!("{ANCHOR} alone needs {n} passes")),
        Err(e) => return Err(e),
    }
    let mut out = Packing::default();
    let mut units: Vec<String> = Vec::new();
    let mut alone = |name: &str| -> Result<(), String> {
        let set = [ANCHOR.to_owned(), name.to_owned()];
        match passes(&set) {
            Ok(1) => Ok(()),
            Ok(n) => Err(format!("needs {n} passes even alone")),
            Err(e) => Err(e),
        }
    };
    for w in wanted.iter().filter(|w| w.name != ANCHOR) {
        match alone(w.name) {
            Ok(()) => units.push(w.name.to_owned()),
            Err(why) if w.parts.is_empty() => out.left_out.push((w.name.to_owned(), why)),
            Err(why) => {
                out.left_out
                    .push((w.name.to_owned(), format!("{why}; replaced by its parts {:?}", w.parts)));
                for &part in w.parts {
                    match alone(part) {
                        Ok(()) => units.push(part.to_owned()),
                        Err(why) => out.left_out.push((part.to_owned(), why)),
                    }
                }
            }
        }
    }
    units.dedup();
    for unit in units {
        let mut placed = false;
        for g in &mut out.groups {
            g.push(unit.clone());
            if passes(g) == Ok(1) {
                placed = true;
                break;
            }
            g.pop();
        }
        if !placed {
            out.groups.push(vec![ANCHOR.to_owned(), unit]);
        }
    }
    if out.groups.is_empty() {
        out.groups.push(anchor);
    }
    Ok(out)
}

/// What the JSON says about how the counters were taken.
pub(crate) const NOTE: &str = "The range profiler serializes ranges: the driver waits for the GPU to go idle at each push and pop, so a stretch's gpu__time_duration is its work alone, and its start/end ticks (taken in the same, serialized frame) can differ from it and from a capture without counters; both are kept. Counters are device-wide, so async compute work beside a direct-queue range counts in it; compute-queue stretches have no range. Each capture takes one single-pass metric group (group.index of group.of, in turn), so metrics from different groups come from different frames.";

/// The prefix of gpuprof's own marks (`super::args::COPIES`): no range is
/// pushed for them, so their stretches keep `counters: null`.
pub(crate) const OWN: &str = "gpuprof:";

const ENV: &str = "LARP_GPU_PROFILE_COUNTERS";
const DLL_ENV: &str = "LARP_NVPERF_DLL";
const DLL: &str = "nvperf_grfx_host.dll";
const NSYS: &str = r"C:\larp\tools\nsys";
/// Ranges a pass may hold (the profiler drops and counts any past it,
/// `ranges_dropped`): a gameplay frame takes some 6500 marks, and the
/// counter data grows with this.
const MAX_RANGES: usize = 16_384;
/// The longest range name, with its NUL.
const NAME_MAX: usize = 128;
const TRACE_BUFFERS: usize = 2;
/// How long ending a session may wait for the card (ms).
const END_TIMEOUT_MS: u32 = 2000;

/// The capture's ranges are pushed.
static COUNTING: AtomicBool = AtomicBool::new(false);
/// Ranges pushed in this capture.
static PUSHED: AtomicU64 = AtomicU64::new(0);
/// Pushes or pops the library refused in this capture.
static REFUSED: AtomicU64 = AtomicU64::new(0);

/// Whether `LARP_GPU_PROFILE_COUNTERS=1` (read once).
pub(crate) fn wanted() -> bool {
    static WANTED: OnceLock<bool> = OnceLock::new();
    *WANTED.get_or_init(|| std::env::var(ENV).is_ok_and(|v| v.trim() == "1"))
}

/// Whether marks push ranges now.
#[inline(always)]
pub(crate) fn counting() -> bool {
    COUNTING.load(Relaxed)
}

/// How a capture's counters were taken, for its JSON (`counters_meta`).
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Meta {
    /// `ok`, or why there are no counters.
    pub(crate) status: String,
    pub(crate) sdk_version: Option<String>,
    pub(crate) chip: Option<String>,
    /// The metrics of this capture's group ([`ANCHOR`] first).
    pub(crate) metrics: Vec<String>,
    /// This capture's group, and how many there are ([`pack`]).
    pub(crate) group: Option<(usize, usize)>,
    /// Metrics asked for and left out or replaced by parts, with why.
    pub(crate) left_out: Vec<(String, String)>,
    /// The config's passes (1).
    pub(crate) passes: usize,
    /// Passes all of [`WANTED`] the chip knows would need as one config.
    pub(crate) full_list_passes: Option<usize>,
    pub(crate) queue: &'static str,
    pub(crate) ranges_pushed: u64,
    pub(crate) ranges_decoded: usize,
    pub(crate) ranges_dropped: usize,
    pub(crate) stretches_with_counters: usize,
}

/// A capture's counters as the session left them: [`Meta`] and the
/// decoded counter data, if any.
pub(crate) struct Taken {
    meta: Meta,
    image: Option<Vec<u8>>,
}

// ----------------------------------------------------------------------------
// The library

/// The loaded library and the config made for this card, once per run.
struct Prepared {
    api: Api,
    version: String,
    chip: CString,
    availability: Vec<u8>,
    groups: Vec<Group>,
    left_out: Vec<(String, String)>,
    full_list_passes: Option<usize>,
}

/// One single-pass metric group: its config and counter data prefix.
struct Group {
    metrics: Vec<String>,
    config: Vec<u8>,
    prefix: Vec<u8>,
}

/// Captures that took a group so far: the next takes the one after.
static ROTATION: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The group of `groups` a capture takes after `taken` captures took one
/// (a capture whose session fails does not count, so its group comes again).
fn turn(taken: &std::sync::atomic::AtomicUsize, groups: usize) -> usize {
    taken.load(Relaxed) % groups.max(1)
}

static PREPARED: OnceLock<Result<Prepared, String>> = OnceLock::new();

fn prepared() -> Option<&'static Prepared> {
    PREPARED.get().and_then(|p| p.as_ref().ok())
}

/// `f`'s status as a result: the call's name and the status on failure.
fn check(name: &str, status: Status) -> Result<(), String> {
    if status == STATUS_SUCCESS {
        return Ok(());
    }
    let why = match status {
        STATUS_INSUFFICIENT_PRIVILEGE | STATUS_PROFILING_NOT_ALLOWED => {
            " (GPU performance counters are restricted to admins: NVIDIA Control Panel > Developer > Manage GPU Performance Counters > allow all users)"
        }
        _ => "",
    };
    Err(format!("{name} failed: NVPA_STATUS_{} ({status}){why}", status_name(status)))
}

/// Calls `api.$f` with `p`, `?`-ing its status.
macro_rules! nv {
    ($api:expr, $f:ident, $p:expr) => {
        // SAFETY: an export of the loaded library and its parameter struct,
        // sized and filled as the header says.
        check(stringify!($f), unsafe { ($api.$f)($p) })
    };
}

/// The library's path: `LARP_NVPERF_DLL` (the file or its folder), else the
/// newest `<nsys>\*\target-windows-x64\nvperf_grfx_host.dll`.
fn locate(env: Option<OsString>, nsys: &Path) -> Result<PathBuf, String> {
    let mut why = String::new();
    if let Some(v) = env.filter(|v| !v.is_empty()) {
        let p = PathBuf::from(v);
        let p = if p.is_dir() { p.join(DLL) } else { p };
        if p.is_file() {
            return Ok(p);
        }
        why = format!("{DLL_ENV}={} is no file; ", p.display());
    }
    let mut found: Vec<PathBuf> = std::fs::read_dir(nsys)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path().join("target-windows-x64").join(DLL))
        .filter(|p| p.is_file())
        .collect();
    found.sort();
    found
        .pop()
        .ok_or_else(|| format!("{why}no {DLL} ({DLL_ENV} unset or wrong, none under {}\\*\\target-windows-x64)", nsys.display()))
}

/// Loads the library at `path` and finds its exports.
fn open(path: &Path) -> Result<Api, String> {
    use windows_sys::Win32::System::LibraryLoader::{LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW};
    let wide: Vec<u16> = path.as_os_str().to_string_lossy().encode_utf16().chain(Some(0)).collect();
    // SAFETY: a terminated path; the altered search finds what the library
    // loads from its own folder.
    let module = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
    if module.is_null() {
        return Err(format!("{} could not be loaded", path.display()));
    }
    Api::resolve(module as usize)
}

/// Loads, initializes and checks the library, and makes the config.
fn prepare(device: &ID3D12Device, queue: &ID3D12CommandQueue) -> Result<Prepared, String> {
    let path = locate(std::env::var_os(DLL_ENV), Path::new(NSYS))?;
    let api = open(&path)?;
    nv!(api, initialize_host, &mut InitializeHost::new())?;
    nv!(api, initialize_target, &mut InitializeTarget::new())?;
    let mut v = QueryVersionNumber::new();
    v.api_set = API_SET_D3D12_PROFILER;
    let version = match nv!(api, query_version_number, &mut v) {
        Ok(()) => format!(
            "{} (d3d12 profiler api {}.{}.{}, rel {}.{}.{})",
            path.parent()
                .and_then(Path::parent)
                .and_then(Path::file_name)
                .map_or("?".into(), |f| f.to_string_lossy()),
            v.major,
            v.minor,
            v.patch,
            v.rel_major,
            v.rel_minor,
            v.rel_patch
        ),
        Err(e) => format!("unknown ({e})"),
    };
    tracing::info!(dll = %path.display(), version = %version, "gpu_profile: counters: Nsight Perf SDK loaded");
    nv!(api, d3d12_load_driver, &mut D3D12LoadDriver::new())?;
    let mut d = D3D12DeviceGetDeviceIndex::new();
    d.device = device.as_raw();
    nv!(api, d3d12_device_get_device_index, &mut d)?;
    let mut n = DeviceGetNames::new();
    n.device_index = d.device_index;
    nv!(api, device_get_names, &mut n)?;
    // SAFETY: the library's own terminated strings, kept while it is loaded.
    let (chip, device_name) = unsafe { (text(n.chip_name), text(n.device_name)) };
    let mut s = D3D12IsGpuSupported::new();
    s.device_index = d.device_index;
    nv!(api, d3d12_is_gpu_supported, &mut s)?;
    if s.is_supported == 0 {
        return Err(format!(
            "the range profiler does not support {device_name} ({chip}): architecture {}, sli {}, cmp {}, wsl {}, sku {} (1 = unsupported)",
            s.gpu_architecture_support_level,
            s.sli_support_level,
            s.cmp_support_level,
            s.wsl_support_level,
            s.sku_support_level
        ));
    }
    let chip = CString::new(chip).map_err(|e| e.to_string())?;
    let availability = availability(&api, queue).unwrap_or_else(|e| {
        tracing::warn!("gpu_profile: counters: no counter availability ({e}); scheduling without it");
        Vec::new()
    });
    let evaluator = Evaluator::new(&api, &chip, &availability, None)?;
    let mut deps: HashMap<String, Result<Vec<CString>, String>> = HashMap::new();
    let mut raw_of = |names: &[String]| -> Result<Vec<CString>, String> {
        let mut out: Vec<CString> = Vec::new();
        for n in names {
            let d = deps
                .entry(n.clone())
                .or_insert_with(|| evaluator.request(n).and_then(|r| evaluator.dependencies(&r)));
            for c in d.as_ref().map_err(Clone::clone)? {
                if !out.contains(c) {
                    out.push(c.clone());
                }
            }
        }
        Ok(out)
    };
    // What a true replay would cost: everything asked for that the chip knows, as one config.
    let known: Vec<String> = WANTED
        .iter()
        .map(|w| w.name.to_owned())
        .filter(|n| raw_of(std::slice::from_ref(n)).is_ok())
        .collect();
    let full_list_passes = raw_of(&known)
        .and_then(|raw| schedule(&api, &chip, &availability, &raw, false))
        .map(|(n, _)| n)
        .ok();
    let packing = pack(WANTED, &mut |names| {
        let raw = raw_of(names)?;
        schedule(&api, &chip, &availability, &raw, false).map(|(n, _)| n)
    })?;
    let mut groups = Vec::with_capacity(packing.groups.len());
    for (i, metrics) in packing.groups.iter().enumerate() {
        let raw = raw_of(metrics)?;
        let (passes, config) = schedule(&api, &chip, &availability, &raw, true)?;
        if passes != 1 {
            return Err(format!("group {i} needs {passes} passes"));
        }
        let prefix = prefix(&api, &chip, &raw)?;
        tracing::info!(
            group = i,
            of = packing.groups.len(),
            metrics = ?metrics,
            "gpu_profile: counters: group"
        );
        groups.push(Group {
            metrics: metrics.clone(),
            config,
            prefix,
        });
    }
    drop(evaluator);
    tracing::info!(
        chip = ?chip,
        device = %device_name,
        groups = groups.len(),
        full_list_passes = ?full_list_passes,
        left_out = ?packing.left_out,
        "gpu_profile: counters: config ready (one group per capture, in turn)"
    );
    Ok(Prepared {
        api,
        version,
        chip,
        availability,
        groups,
        left_out: packing.left_out,
        full_list_passes,
    })
}

/// # Safety
/// `p` is null or a terminated string.
unsafe fn text(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    // SAFETY: as the caller says.
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

fn availability(api: &Api, queue: &ID3D12CommandQueue) -> Result<Vec<u8>, String> {
    let mut a = QueueGetCounterAvailability::new();
    a.command_queue = queue.as_raw();
    nv!(api, queue_get_counter_availability, &mut a)?;
    let mut image = vec![0u8; a.counter_availability_image_size];
    a.counter_availability_image = image.as_mut_ptr();
    nv!(api, queue_get_counter_availability, &mut a)?;
    Ok(image)
}

/// A metrics evaluator for `chip` (over `image` if given), with the
/// scratch memory it lives in.
struct Evaluator<'a> {
    api: &'a Api,
    at: *mut c_void,
    _scratch: Vec<u8>,
}

impl<'a> Evaluator<'a> {
    fn new(api: &'a Api, chip: &CStr, availability: &[u8], image: Option<&[u8]>) -> Result<Self, String> {
        let mut s = D3D12MetricsEvaluatorCalculateScratchBufferSize::new();
        s.chip_name = chip.as_ptr();
        nv!(api, d3d12_metrics_evaluator_calculate_scratch_buffer_size, &mut s)?;
        let mut scratch = vec![0u8; s.scratch_buffer_size];
        let mut i = D3D12MetricsEvaluatorInitialize::new();
        i.scratch_buffer = scratch.as_mut_ptr();
        i.scratch_buffer_size = scratch.len();
        i.chip_name = chip.as_ptr();
        if let Some(image) = image {
            (i.counter_data_image, i.counter_data_image_size) = (image.as_ptr(), image.len());
        } else if !availability.is_empty() {
            (i.counter_availability_image, i.counter_availability_image_size) =
                (availability.as_ptr(), availability.len());
        }
        nv!(api, d3d12_metrics_evaluator_initialize, &mut i)?;
        Ok(Evaluator {
            api,
            at: i.metrics_evaluator,
            _scratch: scratch,
        })
    }

    fn request(&self, metric: &str) -> Result<MetricEvalRequest, String> {
        let name = CString::new(metric).map_err(|e| e.to_string())?;
        let mut r = MetricEvalRequest::zeroed();
        let mut c = MetricsEvaluatorConvertMetricNameToMetricEvalRequest::new();
        c.metrics_evaluator = self.at;
        c.metric_name = name.as_ptr();
        c.metric_eval_request = &mut r;
        c.metric_eval_request_struct_size = MetricEvalRequest::SIZE;
        nv!(self.api, metrics_evaluator_convert_metric_name_to_metric_eval_request, &mut c)?;
        Ok(r)
    }

    /// The raw counters `r` needs (not the optional ones).
    fn dependencies(&self, r: &MetricEvalRequest) -> Result<Vec<CString>, String> {
        let mut d = MetricsEvaluatorGetMetricRawDependencies::new();
        d.metrics_evaluator = self.at;
        d.metric_eval_requests = r;
        d.num_metric_eval_requests = 1;
        d.metric_eval_request_struct_size = MetricEvalRequest::SIZE;
        d.metric_eval_request_stride_size = std::mem::size_of::<MetricEvalRequest>();
        nv!(self.api, metrics_evaluator_get_metric_raw_dependencies, &mut d)?;
        let mut names: Vec<*const c_char> = vec![std::ptr::null(); d.num_raw_dependencies];
        let mut optional: Vec<*const c_char> = vec![std::ptr::null(); d.num_optional_raw_dependencies];
        d.raw_dependencies = names.as_mut_ptr();
        d.optional_raw_dependencies = optional.as_mut_ptr();
        nv!(self.api, metrics_evaluator_get_metric_raw_dependencies, &mut d)?;
        Ok(names
            .iter()
            // SAFETY: the evaluator's terminated names, copied while it lives.
            .map(|&p| unsafe { CStr::from_ptr(p) }.to_owned())
            .collect())
    }
}

impl Drop for Evaluator<'_> {
    fn drop(&mut self) {
        let mut d = MetricsEvaluatorDestroy::new();
        d.metrics_evaluator = self.at;
        let _ = nv!(self.api, metrics_evaluator_destroy, &mut d);
    }
}

fn raw(names: &[CString]) -> Vec<RawCounterRequest> {
    names
        .iter()
        .map(|n| RawCounterRequest {
            p_priv: std::ptr::null_mut(),
            raw_counter_name: n.as_ptr(),
            domain: RAW_COUNTER_DOMAIN_INVALID,
            keep_instances: 1,
        })
        .collect()
}

/// A raw counter config of `names`: its pass count, and its image if `image`.
fn schedule(api: &Api, chip: &CStr, availability: &[u8], names: &[CString], image: bool) -> Result<(usize, Vec<u8>), String> {
    let mut c = D3D12RawCounterConfigCreate::new();
    c.chip_name = chip.as_ptr();
    c.activity_kind = ACTIVITY_KIND_PROFILER;
    nv!(api, d3d12_raw_counter_config_create, &mut c)?;
    let config = c.raw_counter_config;
    let out = (|| {
        if !availability.is_empty() {
            let mut a = RawCounterConfigSetCounterAvailability::new();
            (a.raw_counter_config, a.counter_availability_image) = (config, availability.as_ptr());
            nv!(api, raw_counter_config_set_counter_availability, &mut a)?;
        }
        let mut d = RawCounterConfigGetAllAvailableRawCounterDomains::new();
        d.raw_counter_config = config;
        nv!(api, raw_counter_config_get_all_available_raw_counter_domains, &mut d)?;
        let mut domains = vec![0u32; d.num_available_domains];
        d.available_domains = domains.as_mut_ptr();
        nv!(api, raw_counter_config_get_all_available_raw_counter_domains, &mut d)?;
        let mut b = RawCounterConfigBeginPassGroup::new();
        (b.raw_counter_config, b.num_domains, b.domains) = (config, domains.len(), domains.as_ptr());
        nv!(api, raw_counter_config_begin_pass_group, &mut b)?;
        let requests = raw(names);
        let mut add = RawCounterConfigAddRawCounters::new();
        add.raw_counter_config = config;
        add.raw_counter_request_struct_size = RawCounterRequest::SIZE;
        (add.num_raw_counter_requests, add.raw_counter_requests) = (requests.len(), requests.as_ptr());
        nv!(api, raw_counter_config_add_raw_counters, &mut add)?;
        let mut e = RawCounterConfigEndPassGroup::new();
        (e.raw_counter_config, e.num_domains, e.domains) = (config, domains.len(), domains.as_ptr());
        nv!(api, raw_counter_config_end_pass_group, &mut e)?;
        let mut g = RawCounterConfigGenerateConfigImage::new();
        g.raw_counter_config = config;
        nv!(api, raw_counter_config_generate_config_image, &mut g)?;
        let mut p = RawCounterConfigGetNumPasses::new();
        p.raw_counter_config = config;
        nv!(api, raw_counter_config_get_num_passes, &mut p)?;
        let mut bytes = Vec::new();
        if image {
            let mut i = RawCounterConfigGetConfigImage::new();
            i.raw_counter_config = config;
            nv!(api, raw_counter_config_get_config_image, &mut i)?;
            bytes = vec![0u8; i.bytes_copied];
            (i.bytes_allocated, i.buffer) = (bytes.len(), bytes.as_mut_ptr());
            nv!(api, raw_counter_config_get_config_image, &mut i)?;
            bytes.truncate(i.bytes_copied);
        }
        Ok((p.num_passes, bytes))
    })();
    let mut d = RawCounterConfigDestroy::new();
    d.raw_counter_config = config;
    let _ = nv!(api, raw_counter_config_destroy, &mut d);
    out
}

/// The counter data prefix for `names`.
fn prefix(api: &Api, chip: &CStr, names: &[CString]) -> Result<Vec<u8>, String> {
    let mut c = CounterDataBuilderCreate::new();
    c.chip_name = chip.as_ptr();
    nv!(api, counter_data_builder_create, &mut c)?;
    let builder = c.counter_data_builder;
    let out = (|| {
        let requests = raw(names);
        let mut add = CounterDataBuilderAddRawCounters::new();
        add.counter_data_builder = builder;
        add.raw_counter_request_struct_size = RawCounterRequest::SIZE;
        (add.num_raw_counter_requests, add.raw_counter_requests) = (requests.len(), requests.as_ptr());
        nv!(api, counter_data_builder_add_raw_counters, &mut add)?;
        let mut p = CounterDataBuilderGetCounterDataPrefix::new();
        p.counter_data_builder = builder;
        nv!(api, counter_data_builder_get_counter_data_prefix, &mut p)?;
        let mut bytes = vec![0u8; p.bytes_copied];
        (p.bytes_allocated, p.buffer) = (bytes.len(), bytes.as_mut_ptr());
        nv!(api, counter_data_builder_get_counter_data_prefix, &mut p)?;
        bytes.truncate(p.bytes_copied);
        Ok(bytes)
    })();
    let mut d = CounterDataBuilderDestroy::new();
    d.counter_data_builder = builder;
    let _ = nv!(api, counter_data_builder_destroy, &mut d);
    out
}

// ----------------------------------------------------------------------------
// The session

/// A profiling session on the direct queue, for one capture.
struct Session {
    queue: ID3D12CommandQueue,
    image: Vec<u8>,
    scratch: Vec<u8>,
    in_pass: bool,
    /// The thread that services the session's GPU operations until it ends.
    service: Option<std::thread::JoinHandle<()>>,
}

// SAFETY: the queue is free-threaded.
unsafe impl Send for Session {}

struct Current {
    session: Option<Session>,
    meta: Meta,
    image: Option<Vec<u8>>,
}

static CURRENT: Mutex<Option<Current>> = Mutex::new(None);

fn current() -> std::sync::MutexGuard<'static, Option<Current>> {
    CURRENT.lock().unwrap_or_else(|e| e.into_inner())
}

/// As a capture starts, before its first list is recorded: a session
/// and its pass on the direct queue. Whether ranges are pushed.
pub(crate) fn begin() -> bool {
    let started = (|| {
        let host = crate::host::host().ok_or("no host D3D12 device")?;
        let queue = host.host_queue(crate::queues::GRAPHICS).clone();
        let p = PREPARED
            .get_or_init(|| prepare(&host.device, &queue))
            .as_ref()
            .map_err(Clone::clone)?;
        let group = turn(&ROTATION, p.groups.len());
        let session = start(queue, group)?;
        ROTATION.fetch_add(1, Relaxed);
        Ok((session, group))
    })();
    begun(started)
}

/// [`begin`]'s outcome: the capture's state, and the one log line on failure.
fn begun(started: Result<(Session, usize), String>) -> bool {
    PUSHED.store(0, Relaxed);
    REFUSED.store(0, Relaxed);
    let mut meta = Meta {
        queue: "direct",
        ..Meta::default()
    };
    if let Some(p) = prepared() {
        meta.sdk_version = Some(p.version.clone());
        meta.chip = Some(p.chip.to_string_lossy().into_owned());
        meta.left_out = p.left_out.clone();
        meta.full_list_passes = p.full_list_passes;
    }
    let session = match started {
        Ok((s, group)) => {
            if let Some(p) = prepared() {
                meta.metrics = p.groups[group].metrics.clone();
                meta.group = Some((group, p.groups.len()));
                meta.passes = 1;
                tracing::info!(group, of = p.groups.len(), metrics = ?meta.metrics, "gpu_profile: counters: this capture's group");
            }
            meta.status = "ok".to_owned();
            Some(s)
        }
        Err(e) => {
            tracing::warn!("gpu_profile: counters unavailable, timestamps only: {e}");
            meta.status = e;
            None
        }
    };
    let on = session.is_some();
    *current() = Some(Current {
        session,
        meta,
        image: None,
    });
    COUNTING.store(on, Relaxed);
    on
}

fn start(queue: ID3D12CommandQueue, group: usize) -> Result<Session, String> {
    let p = prepared().ok_or("not prepared")?;
    let api = &p.api;
    let g = &p.groups[group];
    let mut options = CounterDataImageOptions::new();
    (options.counter_data_prefix, options.counter_data_prefix_size) = (g.prefix.as_ptr(), g.prefix.len());
    options.max_num_ranges = MAX_RANGES as u32;
    options.max_num_range_tree_nodes = 2 * MAX_RANGES as u32;
    options.max_range_name_length = NAME_MAX as u32;
    let mut z = CounterDataImageCalculateSize::new();
    (z.counter_data_image_options_size, z.options) = (CounterDataImageOptions::SIZE, &options);
    nv!(api, counter_data_image_calculate_size, &mut z)?;
    let mut image = vec![0u8; z.counter_data_image_size];
    let mut i = CounterDataImageInitialize::new();
    (i.counter_data_image_options_size, i.options) = (CounterDataImageOptions::SIZE, &options);
    (i.counter_data_image_size, i.counter_data_image) = (image.len(), image.as_mut_ptr());
    nv!(api, counter_data_image_initialize, &mut i)?;
    let mut s = CounterDataImageCalculateScratchBufferSize::new();
    (s.counter_data_image_size, s.counter_data_image) = (image.len(), image.as_mut_ptr());
    nv!(api, counter_data_image_calculate_scratch_buffer_size, &mut s)?;
    let mut scratch = vec![0u8; s.counter_data_scratch_buffer_size];
    let mut si = CounterDataImageInitializeScratchBuffer::new();
    (si.counter_data_image_size, si.counter_data_image) = (image.len(), image.as_mut_ptr());
    (si.counter_data_scratch_buffer_size, si.counter_data_scratch_buffer) = (scratch.len(), scratch.as_mut_ptr());
    nv!(api, counter_data_image_initialize_scratch_buffer, &mut si)?;
    let mut t = CalcTraceBufferSize::new();
    (t.max_ranges_per_pass, t.avg_range_name_length) = (MAX_RANGES, NAME_MAX / 2);
    nv!(api, calc_trace_buffer_size, &mut t)?;
    let mut b = QueueBeginSession::new();
    b.command_queue = queue.as_raw();
    (b.num_trace_buffers, b.trace_buffer_size) = (TRACE_BUFFERS, t.trace_buffer_size);
    (b.max_ranges_per_pass, b.max_launches_per_pass) = (MAX_RANGES, MAX_RANGES);
    nv!(api, queue_begin_session, &mut b)?;
    let raw = queue.as_raw() as usize;
    let service = std::thread::Builder::new()
        .name("larp nvperf service".into())
        .spawn(move || {
            let Some(p) = prepared() else {
                return;
            };
            let mut s = QueueServicePendingGpuOperations::new();
            s.command_queue = raw as *mut c_void;
            (s.num_operations, s.timeout) = (0, u32::MAX);
            if let Err(e) = nv!(p.api, queue_service_pending_gpu_operations, &mut s) {
                tracing::warn!("gpu_profile: counters: {e}");
            }
        })
        .ok();
    let mut session = Session {
        queue,
        image,
        scratch,
        in_pass: false,
        service,
    };
    let mut c = QueueSetConfig::new();
    c.command_queue = session.queue.as_raw();
    (c.config, c.config_size) = (g.config.as_ptr(), g.config.len());
    (c.min_nesting_level, c.num_nesting_levels, c.pass_index, c.target_nesting_level) = (1, 1, 0, 1);
    let mut b = QueueBeginPass::new();
    b.command_queue = session.queue.as_raw();
    let begun = nv!(api, queue_set_config, &mut c).and_then(|()| nv!(api, queue_begin_pass, &mut b));
    if let Err(e) = begun {
        end(&mut session);
        return Err(e);
    }
    session.in_pass = true;
    tracing::info!(
        trace_buffer_bytes = t.trace_buffer_size,
        counter_data_bytes = session.image.len(),
        "gpu_profile: counters: session and pass begun on the direct queue"
    );
    Ok(session)
}

/// Ends `s`'s session, waiting up to [`END_TIMEOUT_MS`] for the card.
fn end(s: &mut Session) {
    let Some(p) = prepared() else {
        return;
    };
    let mut e = QueueEndSession::new();
    (e.command_queue, e.timeout) = (s.queue.as_raw(), END_TIMEOUT_MS);
    if let Err(err) = nv!(p.api, queue_end_session, &mut e) {
        tracing::warn!("gpu_profile: counters: {err}");
    }
    if e.timeout_expired != 0 {
        tracing::warn!("gpu_profile: counters: the session's end timed out after {END_TIMEOUT_MS} ms");
    }
    if let Some(t) = s.service.take() {
        if t.is_finished() {
            let _ = t.join();
        } else {
            tracing::warn!("gpu_profile: counters: the service thread is still running; left to finish");
        }
    }
}

/// A range named `name` on `list` (open, recording), behind everything
/// recorded so far. Whether it was pushed (and so must be popped).
pub(crate) fn push(list: &ID3D12GraphicsCommandList, name: &str) -> bool {
    let Some(p) = prepared() else {
        return false;
    };
    let name = range_name(name);
    let mut r = CommandListPushRange::new();
    (r.command_list, r.range_name) = (list.as_raw(), name.as_ptr());
    match nv!(p.api, command_list_push_range, &mut r) {
        Ok(()) => {
            PUSHED.fetch_add(1, Relaxed);
            true
        }
        Err(e) => {
            if REFUSED.fetch_add(1, Relaxed) == 0 {
                tracing::warn!("gpu_profile: counters: {e}");
            }
            false
        }
    }
}

/// Ends the range [`push`] opened on `list`.
pub(crate) fn pop(list: &ID3D12GraphicsCommandList) {
    let Some(p) = prepared() else {
        return;
    };
    let mut r = CommandListPopRange::new();
    r.command_list = list.as_raw();
    if let Err(e) = nv!(p.api, command_list_pop_range, &mut r)
        && REFUSED.fetch_add(1, Relaxed) == 0
    {
        tracing::warn!("gpu_profile: counters: {e}");
    }
}

/// `name` as a range name: at most [`NAME_MAX`] bytes with its NUL.
fn range_name(name: &str) -> CString {
    let mut end = name.len().min(NAME_MAX - 1);
    while !name.is_char_boundary(end) {
        end -= 1;
    }
    CString::new(name[..end].replace('\0', " ")).unwrap_or_default()
}

/// The key a range is joined to its stretch by: its name up to the space.
fn key(name: &str) -> &str {
    name.split(' ').next().unwrap_or(name)
}

/// At the present that ends the captured frame: no more ranges, and the pass ends.
pub(crate) fn end_pass() {
    COUNTING.store(false, Relaxed);
    let mut cur = current();
    let Some(c) = cur.as_mut() else {
        return;
    };
    let Some(s) = c.session.as_mut().filter(|s| s.in_pass) else {
        return;
    };
    s.in_pass = false;
    let Some(p) = prepared() else {
        return;
    };
    let mut e = QueueEndPass::new();
    e.command_queue = s.queue.as_raw();
    if let Err(err) = nv!(p.api, queue_end_pass, &mut e) {
        tracing::warn!("gpu_profile: counters: {err}");
        c.meta.status = err;
        if let Some(mut s) = c.session.take() {
            end(&mut s);
        }
    }
}

/// While the capture settles: decodes what the card wrote. Whether the
/// counters need no more presents (decoded, failed, or none).
pub(crate) fn settled() -> bool {
    let mut cur = current();
    let Some(c) = cur.as_mut() else {
        return true;
    };
    let (Some(s), Some(p)) = (c.session.as_mut(), prepared()) else {
        return true;
    };
    let mut d = QueueDecodeCounters::new();
    d.command_queue = s.queue.as_raw();
    (d.counter_data_image_size, d.counter_data_image) = (s.image.len(), s.image.as_mut_ptr());
    (d.counter_data_scratch_buffer_size, d.counter_data_scratch_buffer) = (s.scratch.len(), s.scratch.as_mut_ptr());
    let decoded = nv!(p.api, queue_decode_counters, &mut d);
    c.meta.ranges_dropped += d.num_ranges_dropped;
    if d.num_ranges_dropped != 0 || d.num_trace_bytes_dropped != 0 {
        tracing::warn!(
            ranges = d.num_ranges_dropped,
            trace_bytes = d.num_trace_bytes_dropped,
            "gpu_profile: counters: the profiler dropped ranges"
        );
    }
    let done = match decoded {
        Err(e) => {
            tracing::warn!("gpu_profile: counters: {e}");
            c.meta.status = e;
            true
        }
        Ok(()) if d.all_passes_collected != 0 => {
            c.image = Some(std::mem::take(&mut s.image));
            true
        }
        Ok(()) => false,
    };
    if done && let Some(mut s) = c.session.take() {
        end(&mut s);
    }
    done
}

/// The capture is read with its counters not decoded: the session ends.
pub(crate) fn give_up() {
    let mut cur = current();
    let Some(c) = cur.as_mut() else {
        return;
    };
    if let Some(mut s) = c.session.take() {
        c.meta.status = "the counters were not decoded before the capture was read".to_owned();
        tracing::warn!("gpu_profile: counters: {}", c.meta.status);
        end(&mut s);
    }
}

/// The capture's counters, once it is read (`None`: counters were off).
pub(crate) fn take() -> Option<Taken> {
    COUNTING.store(false, Relaxed);
    let c = current().take()?;
    let mut meta = c.meta;
    meta.ranges_pushed = PUSHED.load(Relaxed);
    Some(Taken { meta, image: c.image })
}

/// Off the present thread, before the capture is written: each range's
/// values joined to its stretch, and the capture's [`Meta`].
pub(crate) fn attach(capture: &mut super::report::Capture, taken: Option<Taken>) {
    let Some(Taken { mut meta, image }) = taken else {
        return;
    };
    let mut ranges = Vec::new();
    if let (Some(image), Some(p)) = (image, prepared()) {
        match evaluate(p, &meta.metrics, &image) {
            Ok(r) => ranges = r,
            Err(e) => {
                tracing::warn!("gpu_profile: counters: {e}");
                meta.status = e;
            }
        }
    }
    join(capture, meta, ranges);
}

/// Puts each range's values on the stretch it was pushed for (by
/// [`key`]), and `meta` on the capture.
pub(crate) fn join(capture: &mut super::report::Capture, mut meta: Meta, ranges: Vec<(String, Vec<f64>)>) {
    meta.ranges_decoded = ranges.len();
    let by_key: HashMap<&str, &Vec<f64>> = ranges.iter().map(|(n, v)| (key(n), v)).collect();
    let mut matched = 0;
    for stretch in capture.runs.iter_mut().flat_map(|r| r.stretches.iter_mut()) {
        stretch.counters = stretch
            .range
            .as_deref()
            .and_then(|r| by_key.get(key(r)))
            .map(|v| meta.metrics.iter().cloned().zip(v.iter().copied()).collect());
        matched += usize::from(stretch.counters.is_some());
    }
    meta.stretches_with_counters = matched;
    tracing::info!(
        ranges = meta.ranges_decoded,
        pushed = meta.ranges_pushed,
        stretches = matched,
        status = %meta.status,
        "gpu_profile: counters joined"
    );
    capture.counters = Some(meta);
}

/// Each decoded range's name and its values, in `metrics` order.
fn evaluate(p: &Prepared, metrics: &[String], image: &[u8]) -> Result<Vec<(String, Vec<f64>)>, String> {
    let api = &p.api;
    let e = Evaluator::new(api, &p.chip, &p.availability, Some(image))?;
    let mut a = MetricsEvaluatorSetDeviceAttributes::new();
    a.metrics_evaluator = e.at;
    (a.counter_data_image, a.counter_data_image_size) = (image.as_ptr(), image.len());
    nv!(api, metrics_evaluator_set_device_attributes, &mut a)?;
    let requests = metrics
        .iter()
        .map(|m| e.request(m))
        .collect::<Result<Vec<_>, _>>()?;
    let mut n = CounterDataGetNumRanges::new();
    n.counter_data_image = image.as_ptr();
    nv!(api, counter_data_get_num_ranges, &mut n)?;
    let mut out = Vec::with_capacity(n.num_ranges);
    for range in 0..n.num_ranges {
        let mut d = CounterDataGetRangeDescriptions::new();
        (d.counter_data_image, d.range_index) = (image.as_ptr(), range);
        nv!(api, counter_data_get_range_descriptions, &mut d)?;
        let mut names: Vec<*const c_char> = vec![std::ptr::null(); d.num_descriptions];
        d.descriptions = names.as_mut_ptr();
        nv!(api, counter_data_get_range_descriptions, &mut d)?;
        // SAFETY: the counter data's terminated names.
        let name = names.iter().map(|&s| unsafe { text(s) }).collect::<Vec<_>>().join("/");
        let mut values = vec![f64::NAN; requests.len()];
        let mut v = MetricsEvaluatorEvaluateToGpuValues::new();
        v.metrics_evaluator = e.at;
        (v.metric_eval_requests, v.num_metric_eval_requests) = (requests.as_ptr(), requests.len());
        v.metric_eval_request_struct_size = MetricEvalRequest::SIZE;
        v.metric_eval_request_stride_size = std::mem::size_of::<MetricEvalRequest>();
        (v.counter_data_image, v.counter_data_image_size) = (image.as_ptr(), image.len());
        (v.range_index, v.metric_values) = (range, values.as_mut_ptr());
        nv!(api, metrics_evaluator_evaluate_to_gpu_values, &mut v)?;
        out.push((name, values));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("larp-nvperf-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).expect("scratch folder");
        d
    }

    #[test]
    fn nvperf_missing_dll_falls_back_to_timestamps() {
        // Nothing to find: no env, an empty Nsight Systems folder.
        let empty = scratch("empty");
        let e = locate(None, &empty).expect_err("nothing to load");
        assert!(e.contains(DLL) && e.contains("target-windows-x64"), "{e}");
        let e = locate(Some(empty.join("nope.dll").into_os_string()), &empty).expect_err("a wrong env path");
        assert!(e.contains(DLL_ENV), "{e}");

        // Found by the search, but not a library.
        let nsys = scratch("nsys");
        for v in ["2026.3.1", "2026.4.0"] {
            let dir = nsys.join(v).join("target-windows-x64");
            std::fs::create_dir_all(&dir).expect("version folder");
            std::fs::write(dir.join(DLL), b"not a library").expect("stand-in");
        }
        let found = locate(None, &nsys).expect("the newest is found");
        assert!(found.ends_with(Path::new("2026.4.0").join("target-windows-x64").join(DLL)));
        let e = open(&found).err().expect("a stand-in does not load");
        assert!(e.contains("could not be loaded"), "{e}");

        // The capture goes on with timestamps only, and says why.
        let started = locate(None, &empty).and_then(|p| open(&p)).and_then(|_| Err::<(Session, usize), String>("unreachable".to_owned()));
        assert!(!begun(started));
        assert!(!counting());
        assert!(!push_would_run());
        let taken = take().expect("the capture keeps why");
        assert_eq!(taken.meta.queue, "direct");
        assert!(taken.meta.status.contains(DLL), "{}", taken.meta.status);
        assert!(taken.image.is_none());
        assert!(settled());
        assert!(take().is_none());
        let _ = std::fs::remove_dir_all(empty);
        let _ = std::fs::remove_dir_all(nsys);
    }

    /// Whether a push would reach the library (none is loaded here).
    fn push_would_run() -> bool {
        prepared().is_some()
    }

    /// A stand-in for the SDK's scheduler: each metric uses so many counter
    /// slots, a pass holds 8, and names it does not know are refused.
    fn oracle(names: &[String]) -> Result<usize, String> {
        let mut slots = 0usize;
        for n in names {
            slots += match n.as_str() {
                ANCHOR => 1,
                "big" => 30,
                "big.a" | "big.b" => 4,
                "big.huge" => 9,
                "m3" => 3,
                "m5" => 5,
                "m2" => 2,
                "m6" => 6,
                _ => return Err(format!("unknown metric {n}")),
            };
        }
        Ok(slots.div_ceil(8).max(1))
    }

    #[test]
    fn nvperf_pack_groups_against_a_synthetic_pass_oracle() {
        let wanted = [
            Want { name: ANCHOR, parts: &[] },
            Want { name: "big", parts: &["big.a", "big.huge", "big.b"] },
            Want { name: "m5", parts: &[] },
            Want { name: "nope", parts: &[] },
            Want { name: "m3", parts: &[] },
            Want { name: "m6", parts: &[] },
            Want { name: "m2", parts: &[] },
        ];
        let mut calls = 0;
        let p = pack(&wanted, &mut |n| {
            calls += 1;
            oracle(n)
        })
        .expect("packs");
        // "big" alone needs 4 passes, so its parts stand in (big.huge needs
        // 2 even alone); then first fit in order: big.a, big.b (1+4+4 > 8:
        // a new group), m5 (new), m3 (beside big.a), m6 (new), m2 (beside big.b).
        assert_eq!(
            p.groups,
            vec![
                vec![ANCHOR, "big.a", "m3"],
                vec![ANCHOR, "big.b", "m2"],
                vec![ANCHOR, "m5"],
                vec![ANCHOR, "m6"],
            ]
            .into_iter()
            .map(|g| g.into_iter().map(str::to_owned).collect::<Vec<_>>())
            .collect::<Vec<_>>()
        );
        for g in &p.groups {
            assert_eq!(g[0], ANCHOR);
            assert_eq!(oracle(g), Ok(1), "{g:?}");
        }
        let left: Vec<&str> = p.left_out.iter().map(|(m, _)| m.as_str()).collect();
        assert_eq!(left, ["big", "big.huge", "nope"]);
        assert!(p.left_out[0].1.contains("4 passes") && p.left_out[0].1.contains("big.a"));
        assert!(p.left_out[1].1.contains("2 passes"));
        assert!(p.left_out[2].1.contains("unknown"));
        assert!(calls > 0);

        // Nothing but the anchor fits: one group of the anchor.
        let only = pack(&[Want { name: "nope", parts: &[] }], &mut oracle).expect("packs");
        assert_eq!(only.groups, vec![vec![ANCHOR.to_owned()]]);
        // An anchor that does not fit one pass is an error.
        assert!(pack(&wanted, &mut |_| Ok(2)).is_err());
    }

    #[test]
    fn nvperf_groups_rotate_across_captures() {
        let taken = std::sync::atomic::AtomicUsize::new(0);
        let mut seen = Vec::new();
        for capture in 0..7 {
            let g = turn(&taken, 3);
            seen.push(g);
            // The fourth capture's session fails: its group comes again.
            if capture != 3 {
                taken.fetch_add(1, Relaxed);
            }
        }
        assert_eq!(seen, [0, 1, 2, 0, 0, 1, 2]);
        assert_eq!(turn(&taken, 1), 0);
        assert_eq!(turn(&taken, 0), 0);
    }

    #[test]
    fn nvperf_range_names_fit_and_join_by_key() {
        assert!(super::super::args::COPIES.starts_with(OWN));
        let long = format!("L3.7 {}é", "x".repeat(200));
        let n = range_name(&long);
        assert!(n.as_bytes().len() < NAME_MAX);
        assert!(n.to_str().is_ok());
        assert_eq!(key(n.to_str().unwrap()), "L3.7");
        assert_eq!(key("L12.0"), "L12.0");
    }
}
