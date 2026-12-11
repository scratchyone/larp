//! HDR presentation (`LARP_HDR=1`): display luminance for
//! `XDisplayTryEnableHdrMode`, and the swap chain color space selected from
//! the scene plane passed to PresentX.
//!
//! The settings' `hdr`, `hdr_paper_white` and `hdr_peak_nits` rows (F10 and
//! `settings.ini`) ask for the same things as the variables. A variable
//! wins over its row, and that is decided in one place for all three:
//! `larp_hle::settings` gives the `ask_*` functions here the variable's
//! value where one is set, else the row's. What was asked is then taken
//! first for all three ([`hdr_wanted`], [`nits_wanted`]); the variable is
//! read here only with nothing asked (a value the settings do not take,
//! the old `DARNER_*` names).
//!
//! Ported from Darner (`host/hdr.rs`, GPL-3.0-or-later).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_COLOR_SPACE_CUSTOM, DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709,
    DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709,
    DXGI_COLOR_SPACE_TYPE, DXGI_FORMAT, DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_OUTPUT_DESC1, IDXGIFactory1, IDXGIOutput, IDXGIOutput6, IDXGISwapChain3,
};
use windows::core::Interface;

static HDR_ACTIVE: AtomicBool = AtomicBool::new(false);

/// What the settings ask of HDR10 output: 0 nothing, 1 off, 2 on.
static HDR_ASKED: AtomicU8 = AtomicU8::new(0);
/// The paper white the settings ask for, as an `f32`'s bits; 0 nothing.
static PAPER_WHITE_ASKED: AtomicU32 = AtomicU32::new(0);
/// The peak luminance the settings ask for, as an `f32`'s bits; 0 nothing
/// (the display's own).
static MAX_NITS_ASKED: AtomicU32 = AtomicU32::new(0);

/// The settings' `hdr` row: on, off, or `None` for the layer's default
/// (the variable, else off). The swap chain's colour space is chosen once
/// ([`display_info`]), so it is for the next start.
pub fn ask_hdr(on: Option<bool>) {
    HDR_ASKED.store(
        match on {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Relaxed,
    );
}

/// The settings' `hdr_paper_white` row, in nits; `None` for the default
/// (the variable, else 150). Live: the composer reads it at every present.
pub fn ask_paper_white(nits: Option<f32>) {
    PAPER_WHITE_ASKED.store(asked_bits(nits, PAPER_WHITE_RANGE), Ordering::Relaxed);
}

/// The settings' `hdr_peak_nits` row: the peak luminance the title is told
/// the display has, which its own tone mapping aims at; `None` for the
/// display's own (the variable, else what DXGI reports). Read once
/// ([`display_info`]), so it is for the next start.
pub fn ask_max_nits(nits: Option<f32>) {
    MAX_NITS_ASKED.store(asked_bits(nits, MAX_NITS_RANGE), Ordering::Relaxed);
}

const PAPER_WHITE_RANGE: (f32, f32) = (80.0, 500.0);
const MAX_NITS_RANGE: (f32, f32) = (200.0, 10_000.0);

/// A value asked for as kept in its atomic: within `range`, 0 for none or
/// one that is not a number.
fn asked_bits(nits: Option<f32>, range: (f32, f32)) -> u32 {
    match nits {
        Some(v) if v.is_finite() => v.clamp(range.0, range.1).to_bits(),
        _ => 0,
    }
}

/// What [`asked_bits`] kept.
fn asked_nits(bits: u32) -> Option<f32> {
    (bits != 0).then(|| f32::from_bits(bits))
}

/// A number of nits: what the settings ask (the variable's value where one
/// is set, else the row's), else the variable as read here, as
/// [`hdr_wanted`] decides on and off.
fn nits_wanted(asked: Option<f32>, env: Option<f32>) -> Option<f32> {
    asked.or(env)
}

/// The peak a `LARP_HDR_MAX_NITS` value gives: none for one that is not a
/// number, else the number within 200..=10000.
fn env_max_nits(value: Option<&str>) -> Option<f32> {
    value
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .map(|n| n.clamp(MAX_NITS_RANGE.0, MAX_NITS_RANGE.1))
}

/// Whether HDR10 output is on: what the settings ask (0 nothing, 1 off,
/// 2 on), else the variable.
fn hdr_wanted(asked: u8, env_on: bool) -> bool {
    match asked {
        1 => false,
        2 => true,
        _ => env_on,
    }
}

/// Whether HDR10 output was opted in, by `LARP_HDR=1` or the settings'
/// `hdr` row.
pub fn hdr_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let env_on = *ON.get_or_init(|| {
        larp_core::switch::var("LARP_HDR").is_ok_and(|v| asked_on(&v))
            || larp_core::switch::var("DARNER_HDR").is_ok_and(|v| asked_on(&v))
    });
    hdr_wanted(HDR_ASKED.load(Ordering::Relaxed), env_on)
}

/// Whether a `LARP_HDR` value asks for HDR10: `1`, the spaces around it
/// left out (a cmd line's `set LARP_HDR=1 && ...` leaves `1 `, which kept
/// HDR off with nothing said), as `LARP_HDR_PAPER_WHITE` is read.
fn asked_on(value: &str) -> bool {
    value.trim() == "1"
}

#[cfg(test)]
mod ask_tests {
    use super::{
        HDR_ASKED, MAX_NITS_RANGE, PAPER_WHITE_RANGE, ask_hdr, asked_bits, asked_nits, asked_on, env_max_nits, env_paper_white,
        hdr_wanted, nits_wanted,
    };
    use std::sync::atomic::Ordering;

    #[test]
    fn the_settings_row_has_the_last_word_on_hdr_and_nothing_asked_leaves_the_variable() {
        assert!(!hdr_wanted(0, false), "off by default");
        assert!(hdr_wanted(0, true));
        assert!(!hdr_wanted(1, true));
        assert!(hdr_wanted(2, false));
    }

    #[test]
    fn on_off_paper_white_and_peak_are_decided_the_same_way() {
        // What the settings ask goes first for each (they hand over the
        // variable's value where one is set), the variable read here last.
        assert_eq!(nits_wanted(Some(203.0), Some(150.0)), Some(203.0));
        assert_eq!(nits_wanted(None, Some(150.0)), Some(150.0));
        assert_eq!(nits_wanted(None, None), None);
        for (asked, env) in [(Some(true), false), (Some(false), true), (None, true), (None, false)] {
            let code = match asked {
                None => 0,
                Some(false) => 1,
                Some(true) => 2,
            };
            let nits = nits_wanted(asked.map(|on| if on { 1.0 } else { 0.0 }), Some(if env { 1.0 } else { 0.0 }));
            assert_eq!(hdr_wanted(code, env), nits == Some(1.0), "asked {asked:?}, variable {env}");
        }
    }

    #[test]
    fn the_peak_variable_is_a_number_within_its_range_or_nothing() {
        assert_eq!(env_max_nits(None), None);
        assert_eq!(env_max_nits(Some("bright")), None);
        assert_eq!(env_max_nits(Some("NaN")), None);
        assert_eq!(env_max_nits(Some(" 1450 ")), Some(1450.0));
        assert_eq!(env_max_nits(Some("50")), Some(200.0));
        assert_eq!(env_max_nits(Some("99999")), Some(10_000.0));
    }

    #[test]
    fn the_hdr_row_is_kept_as_asked_for_the_one_read_at_the_titles_question() {
        // `larp_hle::settings::load` asks before a title thread runs; the
        // title's question (`display_info`) reads this once.
        ask_hdr(Some(true));
        assert_eq!(HDR_ASKED.load(Ordering::Relaxed), 2);
        ask_hdr(Some(false));
        assert_eq!(HDR_ASKED.load(Ordering::Relaxed), 1);
        ask_hdr(None);
        assert_eq!(HDR_ASKED.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn a_value_asked_for_is_kept_within_its_range_and_none_is_none() {
        assert_eq!(asked_nits(asked_bits(None, PAPER_WHITE_RANGE)), None);
        assert_eq!(asked_nits(asked_bits(Some(f32::NAN), PAPER_WHITE_RANGE)), None);
        assert_eq!(asked_nits(asked_bits(Some(203.0), PAPER_WHITE_RANGE)), Some(203.0));
        assert_eq!(asked_nits(asked_bits(Some(20.0), PAPER_WHITE_RANGE)), Some(80.0));
        assert_eq!(asked_nits(asked_bits(Some(900.0), PAPER_WHITE_RANGE)), Some(500.0));
        assert_eq!(asked_nits(asked_bits(Some(1500.0), MAX_NITS_RANGE)), Some(1500.0));
        assert_eq!(asked_nits(asked_bits(Some(50.0), MAX_NITS_RANGE)), Some(200.0));
        assert_eq!(asked_nits(asked_bits(Some(1e9), MAX_NITS_RANGE)), Some(10_000.0));
    }

    #[test]
    fn the_paper_white_is_150_unless_the_variable_says_a_number() {
        assert_eq!(env_paper_white(None), 150.0);
        assert_eq!(env_paper_white(Some("abc")), 150.0);
        assert_eq!(env_paper_white(Some("NaN")), 150.0);
        assert_eq!(env_paper_white(Some(" 203 ")), 203.0);
        assert_eq!(env_paper_white(Some("50")), 80.0);
        assert_eq!(env_paper_white(Some("2000")), 500.0);
    }

    #[test]
    fn hdr_is_asked_for_by_1_with_spaces_around_it() {
        // `set LARP_HDR=1 && larp.exe ...` in cmd leaves `1 `.
        for v in ["1", "1 ", " 1", "\t1\r\n"] {
            assert!(asked_on(v), "{v:?} asks for HDR");
        }
        for v in ["", "0", " 0 ", "10", "on"] {
            assert!(!asked_on(v), "{v:?} does not");
        }
    }
}

/// Nits (0..=10000) as a PQ (SMPTE ST 2084) code value in 0..=1.
pub(crate) fn nits_to_pq(nits: f32) -> f32 {
    let y = (nits / 10000.0).clamp(0.0, 1.0);
    let p = y.powf(0.159_301_76);
    ((0.835_937_5 + 18.851_563 * p) / (1.0 + 18.6875 * p)).powf(78.84375)
}

/// Whether the swap chain is currently presenting HDR10 (PQ / BT.2020) or scRGB.
pub fn hdr_active() -> bool {
    HDR_ACTIVE.load(Ordering::Relaxed)
}

/// The paper white a `LARP_HDR_PAPER_WHITE` value gives: 150 for none or
/// one that is not a number, else the number within 80..=500.
fn env_paper_white(value: Option<&str>) -> f32 {
    value
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(150.0)
        .clamp(PAPER_WHITE_RANGE.0, PAPER_WHITE_RANGE.1)
}

/// SDR interface brightness in nits on an HDR output: the settings'
/// `hdr_paper_white` row, else `LARP_HDR_PAPER_WHITE` (80..=500), else the
/// "SDR content brightness" Windows uses for the display the title is
/// shown on (its SDR white level), so the title's SDR interface plane looks
/// as SDR content does on that display. 150 when none is known.
pub fn paper_white() -> f32 {
    static NITS: OnceLock<f32> = OnceLock::new();
    let env = || {
        *NITS.get_or_init(|| {
            let value = larp_core::switch::var("LARP_HDR_PAPER_WHITE")
                .or_else(|_| larp_core::switch::var("DARNER_HDR_PAPER_WHITE"))
                .ok()
                .filter(|s| s.trim().parse::<f32>().is_ok_and(f32::is_finite));
            let (nits, from) = match value {
                Some(v) => (env_paper_white(Some(&v)), "LARP_HDR_PAPER_WHITE"),
                None => match chosen_output().and_then(|d| sdr_white_level(&d.DeviceName)) {
                    Some(nits) => (nits.clamp(PAPER_WHITE_RANGE.0, PAPER_WHITE_RANGE.1), "Windows SDR content brightness"),
                    None => (env_paper_white(None), "default"),
                },
            };
            tracing::info!(nits, from, "HDR: interface paper white");
            nits
        })
    };
    asked_nits(PAPER_WHITE_ASKED.load(Ordering::Relaxed)).unwrap_or_else(env)
}

/// The SDR white level Windows composes SDR content at on the display whose
/// GDI name is `device` (`\\.\DISPLAYn`), in nits.
fn sdr_white_level(device: &[u16; 32]) -> Option<f32> {
    use windows::Win32::Devices::Display::{
        DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL, DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME,
        DISPLAYCONFIG_DEVICE_INFO_HEADER, DISPLAYCONFIG_MODE_INFO, DISPLAYCONFIG_PATH_INFO,
        DISPLAYCONFIG_SDR_WHITE_LEVEL, DISPLAYCONFIG_SOURCE_DEVICE_NAME, DisplayConfigGetDeviceInfo,
        GetDisplayConfigBufferSizes, QDC_ONLY_ACTIVE_PATHS, QueryDisplayConfig,
    };
    let end = device.iter().position(|&c| c == 0).unwrap_or(device.len());
    let device = &device[..end];
    // SAFETY: buffers sized by the call that names their sizes; packets
    // whose headers state their own sizes.
    unsafe {
        let (mut paths, mut modes) = (0u32, 0u32);
        GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &mut paths, &mut modes).ok().ok()?;
        let mut path_info = vec![DISPLAYCONFIG_PATH_INFO::default(); paths as usize];
        let mut mode_info = vec![DISPLAYCONFIG_MODE_INFO::default(); modes as usize];
        QueryDisplayConfig(
            QDC_ONLY_ACTIVE_PATHS,
            &mut paths,
            path_info.as_mut_ptr(),
            &mut modes,
            mode_info.as_mut_ptr(),
            None,
        )
        .ok()
        .ok()?;
        path_info.truncate(paths as usize);
        for path in &path_info {
            let mut source = DISPLAYCONFIG_SOURCE_DEVICE_NAME {
                header: DISPLAYCONFIG_DEVICE_INFO_HEADER {
                    r#type: DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME,
                    size: size_of::<DISPLAYCONFIG_SOURCE_DEVICE_NAME>() as u32,
                    adapterId: path.sourceInfo.adapterId,
                    id: path.sourceInfo.id,
                },
                ..Default::default()
            };
            if DisplayConfigGetDeviceInfo(&mut source.header) != 0 {
                continue;
            }
            let name = &source.viewGdiDeviceName;
            let name = &name[..name.iter().position(|&c| c == 0).unwrap_or(name.len())];
            if name != device {
                continue;
            }
            let mut white = DISPLAYCONFIG_SDR_WHITE_LEVEL {
                header: DISPLAYCONFIG_DEVICE_INFO_HEADER {
                    r#type: DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL,
                    size: size_of::<DISPLAYCONFIG_SDR_WHITE_LEVEL>() as u32,
                    adapterId: path.targetInfo.adapterId,
                    id: path.targetInfo.id,
                },
                ..Default::default()
            };
            if DisplayConfigGetDeviceInfo(&mut white.header) != 0 || white.SDRWhiteLevel == 0 {
                return None;
            }
            // 1000 is 80 nits.
            return Some(white.SDRWhiteLevel as f32 * 80.0 / 1000.0);
        }
        None
    }
}

/// The display the title is shown on: the one holding the window once it
/// exists, else the primary display (where it opens). Found among every
/// adapter's outputs by its monitor, so a virtual or second display on
/// another adapter or at another output index is never taken for it. When
/// no output matches, the rendering adapter's first output, then the first
/// HDR output of any adapter (a hybrid laptop's GPU without a display).
fn chosen_output() -> Option<DXGI_OUTPUT_DESC1> {
    use windows::Win32::Foundation::POINT;
    use windows::Win32::Graphics::Gdi::{MONITOR_DEFAULTTOPRIMARY, MonitorFromPoint, MonitorFromWindow};
    // SAFETY: DXGI and monitor queries on handles held by the host or here.
    unsafe {
        let window = crate::host::shown_in();
        let monitor = if window.0.is_null() {
            MonitorFromPoint(POINT { x: 0, y: 0 }, MONITOR_DEFAULTTOPRIMARY)
        } else {
            MonitorFromWindow(window, MONITOR_DEFAULTTOPRIMARY)
        };
        let factory: Option<IDXGIFactory1> = CreateDXGIFactory1().ok();
        let mut outputs = Vec::new();
        if let Some(factory) = &factory {
            for adapter_index in 0.. {
                let Ok(adapter) = factory.EnumAdapters1(adapter_index) else { break };
                for output_index in 0.. {
                    let Ok(output) = adapter.EnumOutputs(output_index) else { break };
                    outputs.extend(output_description(&output));
                }
            }
        }
        if let Some(desc) = outputs.iter().find(|d| !monitor.is_invalid() && d.Monitor == monitor) {
            return Some(*desc);
        }
        let own = crate::host::host()
            .and_then(|host| host.adapter.as_ref())
            .and_then(|adapter| adapter.EnumOutputs(0).ok())
            .and_then(|output| output_description(&output));
        if own.is_some() {
            return own;
        }
        tracing::info!(displays = outputs.len(), "HDR: the title's display not found by its monitor; taking the first HDR output");
        outputs
            .iter()
            .find(|desc| desc.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020)
            .or_else(|| outputs.first())
            .copied()
    }
}

fn output_description(output: &IDXGIOutput) -> Option<DXGI_OUTPUT_DESC1> {
    // SAFETY: a live DXGI output.
    unsafe { output.cast::<IDXGIOutput6>().ok()?.GetDesc1().ok() }
}

/// Host display HDR luminance `[min, max, max_full_frame]` in nits when
/// `LARP_HDR=1` and the Windows display is in HDR mode.
pub fn display_info() -> Option<[f32; 3]> {
    static INFO: OnceLock<Option<[f32; 3]>> = OnceLock::new();
    *INFO.get_or_init(|| {
        if !hdr_enabled() {
            return None;
        }
        let Some(d) = chosen_output() else {
            tracing::warn!("HDR: could not query DXGI output; falling back to SDR");
            return None;
        };
        let name = String::from_utf16_lossy(&d.DeviceName);
        tracing::info!(
            display = name.trim_end_matches('\0'),
            bits = d.BitsPerColor,
            asked_by = if HDR_ASKED.load(Ordering::Relaxed) == 2 { "the settings (the hdr row, or LARP_HDR through it)" } else { "the variable" },
            color_space = d.ColorSpace.0,
            min_nits = d.MinLuminance,
            max_nits = d.MaxLuminance,
            max_full_nits = d.MaxFullFrameLuminance,
            "HDR display output queried via DXGI"
        );
        if d.ColorSpace != DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 {
            tracing::warn!(
                color_space = d.ColorSpace.0,
                "HDR: Windows display is not in HDR mode; falling back to SDR"
            );
            return None;
        }
        let env_max = larp_core::switch::var("LARP_HDR_MAX_NITS").or_else(|_| larp_core::switch::var("DARNER_HDR_MAX_NITS")).ok();
        let override_max = nits_wanted(asked_nits(MAX_NITS_ASKED.load(Ordering::Relaxed)), env_max_nits(env_max.as_deref()));
        let min = if d.MinLuminance > 0.0 && d.MinLuminance.is_finite() {
            d.MinLuminance
        } else {
            0.001
        };
        let mut max = if d.MaxLuminance > 100.0 && d.MaxLuminance.is_finite() {
            d.MaxLuminance
        } else {
            1000.0
        };
        let mut max_full = if d.MaxFullFrameLuminance > 100.0 && d.MaxFullFrameLuminance.is_finite() {
            d.MaxFullFrameLuminance
        } else {
            max
        };
        if let Some(m) = override_max {
            max = m;
            max_full = max_full.min(m);
        }
        Some([min, max, max_full])
    })
}

/// The color space matching the scene plane and the swap chain's storage.
/// An explicit SDR plane stays SDR. When the title omits its color space,
/// retain Darner's HDR format fallback on an HDR display.
pub(crate) fn target_color_space(format: DXGI_FORMAT, plane_color_space: Option<u32>) -> DXGI_COLOR_SPACE_TYPE {
    if display_info().is_none() {
        return DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
    }
    let pq = DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020.0 as u32;
    let scrgb = DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709.0 as u32;
    match plane_color_space {
        Some(0) => DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709,
        Some(space) if space == pq => {
            if format == DXGI_FORMAT_R10G10B10A2_UNORM {
                DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020
            } else {
                DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709
            }
        }
        Some(space) if space == scrgb => {
            if format == DXGI_FORMAT_R16G16B16A16_FLOAT {
                DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709
            } else {
                DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709
            }
        }
        _ if format == DXGI_FORMAT_R10G10B10A2_UNORM => DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020,
        _ if format == DXGI_FORMAT_R16G16B16A16_FLOAT => DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709,
        _ => DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709,
    }
}

const FIRST_RETRY: Duration = Duration::from_millis(100);
const MAX_RETRY: Duration = Duration::from_secs(1);

/// The applied color space and retry schedule of one swap chain. A failed
/// request leaves `applied` unchanged; only a successful DXGI call updates it.
pub(crate) struct ColorSpaceState {
    applied: DXGI_COLOR_SPACE_TYPE,
    requested: DXGI_COLOR_SPACE_TYPE,
    retry_at: Option<Instant>,
    retry_delay: Duration,
    warned: bool,
}

impl ColorSpaceState {
    fn new() -> Self {
        Self {
            applied: DXGI_COLOR_SPACE_CUSTOM,
            requested: DXGI_COLOR_SPACE_CUSTOM,
            retry_at: None,
            retry_delay: FIRST_RETRY,
            warned: false,
        }
    }

    pub(crate) fn applied(&self) -> DXGI_COLOR_SPACE_TYPE {
        self.applied
    }

    /// Check before draining generated frames as well as before calling
    /// DXGI. A new target can be attempted immediately, including a target
    /// that failed earlier but was replaced by another request meanwhile.
    pub(crate) fn should_attempt(&mut self, wanted: DXGI_COLOR_SPACE_TYPE, now: Instant) -> bool {
        if self.requested != wanted {
            self.requested = wanted;
            self.retry_at = None;
            self.retry_delay = FIRST_RETRY;
            self.warned = false;
        }
        self.applied != wanted && self.retry_at.is_none_or(|retry_at| now >= retry_at)
    }

    fn failed(&mut self, now: Instant) -> Duration {
        let delay = self.retry_delay;
        self.retry_at = Some(now + delay);
        self.retry_delay = (delay * 2).min(MAX_RETRY);
        delay
    }

    fn succeeded(&mut self, wanted: DXGI_COLOR_SPACE_TYPE) {
        self.applied = wanted;
        self.requested = wanted;
        self.retry_at = None;
        self.retry_delay = FIRST_RETRY;
        self.warned = false;
    }
}

/// A new swap chain's color space has not yet been applied. FP16 chains
/// start in scRGB, so the cache must not assume an SDR initial state.
pub(crate) fn new_swap_chain() -> ColorSpaceState {
    HDR_ACTIVE.store(false, Ordering::Relaxed);
    ColorSpaceState::new()
}

/// Reapply immediately after ResizeBuffers, including HDR-to-SDR changes.
pub(crate) fn reset(color_space: &mut ColorSpaceState) {
    *color_space = new_swap_chain();
}

/// Attempt the scene plane's color space before composition and frame
/// generation, after `should_attempt` permits the change. Failed requests
/// retry after 100 ms, doubling up to one second, with one warning per target.
pub(crate) fn show_color_space(
    swap_chain: &IDXGISwapChain3,
    color_space: &mut ColorSpaceState,
    format: DXGI_FORMAT,
    plane_color_space: Option<u32>,
    frame: u64,
) {
    let wanted = target_color_space(format, plane_color_space);
    // SAFETY: the presenter's live swap chain.
    let support = unsafe { swap_chain.CheckColorSpaceSupport(wanted) }.unwrap_or(0);
    // SAFETY: the presenter's live swap chain and a valid DXGI color space.
    // DXGI reports whether this format/output combination supports it.
    match unsafe { swap_chain.SetColorSpace1(wanted) } {
        Ok(()) => {
            color_space.succeeded(wanted);
            HDR_ACTIVE.store(
                wanted == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020
                    || wanted == DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709,
                Ordering::Relaxed,
            );
            tracing::info!(
                color_space = wanted.0,
                format = format.0,
                ?plane_color_space,
                support,
                frame,
                "swap chain color space set"
            );
        }
        Err(error) => {
            let delay = color_space.failed(Instant::now());
            if !color_space.warned {
                color_space.warned = true;
                tracing::warn!(
                    %error,
                    color_space = wanted.0,
                    format = format.0,
                    ?plane_color_space,
                    support,
                    frame,
                    retry_ms = delay.as_millis() as u64,
                    "swap chain color space not set; retrying with backoff"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pq_codes_of_reference_levels() {
        // ST 2084: 0 nits is 0, 100 nits 0.5081, 203 nits 0.5806, 1000 nits 0.7518, 10000 nits 1.
        for (nits, code) in [(0.0, 0.0), (100.0, 0.5081), (203.0, 0.5806), (1000.0, 0.7518), (10000.0, 1.0)] {
            assert!((nits_to_pq(nits) - code).abs() < 0.001, "{nits} nits: {}", nits_to_pq(nits));
        }
    }

    #[test]
    fn hdr_is_asked_for_by_1_with_spaces_around_it() {
        for v in ["1", "1 ", " 1", "\t1\r\n"] {
            assert!(asked_on(v), "{v:?} asks for HDR");
        }
        for v in ["", "0", " 0 ", "10", "on"] {
            assert!(!asked_on(v), "{v:?} does not");
        }
    }

    #[test]
    fn failures_back_off_without_changing_the_applied_color_space() {
        let mut state = ColorSpaceState::new();
        state.succeeded(DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
        let wanted = DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
        let mut now = Instant::now();
        for milliseconds in [100, 200, 400, 800, 1000, 1000] {
            assert!(state.should_attempt(wanted, now));
            let delay = Duration::from_millis(milliseconds);
            assert_eq!(state.failed(now), delay);
            assert_eq!(state.applied(), DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
            assert!(!state.should_attempt(wanted, now + delay - Duration::from_nanos(1)));
            now += delay;
        }
        state.succeeded(wanted);
        assert_eq!(state.applied(), wanted);
        assert!(!state.should_attempt(wanted, now + MAX_RETRY));
    }

    #[test]
    fn target_changes_and_resize_allow_an_immediate_attempt() {
        let mut state = ColorSpaceState::new();
        let sdr = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
        let pq = DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
        let now = Instant::now();
        state.succeeded(sdr);
        assert!(state.should_attempt(pq, now));
        state.failed(now);
        assert!(!state.should_attempt(pq, now));
        assert!(!state.should_attempt(sdr, now));
        assert!(state.should_attempt(pq, now));
        assert_eq!(state.failed(now), FIRST_RETRY);
        assert!(state.should_attempt(DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709, now));
        state.failed(now);
        reset(&mut state);
        assert_eq!(state.applied(), DXGI_COLOR_SPACE_CUSTOM);
        assert!(state.should_attempt(DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709, now));
        assert_eq!(state.failed(now), FIRST_RETRY);
    }

    #[test]
    fn swap_chains_keep_independent_retry_schedules() {
        let mut first = ColorSpaceState::new();
        let mut second = ColorSpaceState::new();
        let wanted = DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
        let now = Instant::now();
        assert!(first.should_attempt(wanted, now));
        first.failed(now);
        assert!(second.should_attempt(wanted, now));
        second.succeeded(wanted);
        assert!(!first.should_attempt(wanted, now));
        assert_eq!(first.applied(), DXGI_COLOR_SPACE_CUSTOM);
        assert_eq!(second.applied(), wanted);
    }
}
