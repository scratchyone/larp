//! New Steam Controller (2026 / Triton) & Steam Deck HD LRA Haptics
//! (`LARP_STEAM_HAPTICS=1`, opt-in, default off).
//!
//! Routes GTA VI's isolated 48 kHz stereo `PadHaptics` PCM submix (`0x144e59960`,
//! effect route 7) fused with all 4 Xbox `SetRumbleState(low, high, left_trigger,
//! right_trigger)` motors directly to Valve's LRA actuators over a shared-access
//! Windows vendor HID handle (`UsagePage == 0xFF00`, `FILE_SHARE_READ |
//! FILE_SHARE_WRITE`), coexisting cleanly with Steam Input.
//!
//! ## Transport & Lane Selection (VID `0x28DE`)
//! - **`0x1302` (Steam Controller 2026 / Triton — USB Wired):**
//!   Native 8 kHz stereo signed 16-bit PCM stream via HID Output Reports `0x86`
//!   (stream configure, Mode `0`) and `0x88` (15 stereo s16 frames / 64-byte
//!   de-interleaved packet, 1875 us period) over an 8-slot overlapped `WriteFile`
//!   ring. Preceded by a 4th-order Butterworth low-pass filter (default 250 Hz,
//!   `LARP_STEAM_HAPTICS_LPF_HZ`) and exact 6:1 decimation (`48 kHz -> 8 kHz`).
//! - **`0x1304` / `0x1305` (Steam Controller 2026 / Triton — Proteus / Nereid 2.4 GHz Puck):**
//!   Native 8 kHz stereo G.711 mu-law PCM stream via `0x86` (Mode `8`) and `0x88`
//!   (31 stereo mu-law frames / 64-byte packet, 3875 us period, `0xFF` silence tail)
//!   over the 8-slot overlapped `WriteFile` ring.
//! - **`0x1303` (Steam Controller 2026 / Triton — Bluetooth LE):**
//!   4-actuator `0x83` (`MsgHapticLfoTone`) high-rate envelope + dominant-frequency
//!   synthesizer over `HidD_SetOutputReport` (preceded by a zero `0x80` rumble clear
//!   on first arm of each cue, 40 ms BLE pacing discipline).
//! - **`0x1205` (Steam Deck LCD / OLED):**
//!   Dual-LRA `0xEA` (`ID_TRIGGER_HAPTIC_CMD`) or `0x8F` (`ID_TRIGGER_HAPTIC_PULSE`)
//!   65-byte Feature Report synthesizer over `HidD_SetFeature`.
//! - **`LARP_STEAM_HID_PID=<hex>` (or `<VID>:<PID>`):**
//!   1-line hardware override to add or pin any Valve revision PID.
//!
//! While actively streaming, `gameinput.rs` suppresses redundant `XInputSetState`
//! rumble so Steam Input's virtual XInput translator never sends competing `0x80`
//! rumble reports into the controller's haptic engine.

use std::collections::VecDeque;
use std::f32::consts::TAU;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Mutex;

/// Valve Software USB Vendor ID.
pub const VALVE_VID: u16 = 0x28DE;
/// Steam Controller (2026 / Triton) — USB wired.
pub const PID_TRITON_USB: u16 = 0x1302;
/// Steam Controller (2026 / Triton) — Bluetooth LE.
pub const PID_TRITON_BLE: u16 = 0x1303;
/// Steam Controller (2026 / Triton) — Proteus 2.4 GHz wireless puck/dongle.
pub const PID_TRITON_PROTEUS: u16 = 0x1304;
/// Steam Controller (2026 / Triton) — Nereid 2.4 GHz wireless dongle.
pub const PID_TRITON_NEREID: u16 = 0x1305;
/// Steam Deck (LCD / OLED) integrated controller.
pub const PID_STEAM_DECK: u16 = 0x1205;

/// Valve vendor-defined HID usage page (non-mouse/non-keyboard; shared-open safe alongside Steam).
pub const VALVE_VENDOR_USAGE_PAGE: u16 = 0xFF00;

/// Triton HID Output Report IDs (SDL3 `ValveTritonOutReportMessageIDs` + firmware `0x86`/`0x88`).
pub const REPORT_TRITON_RUMBLE: u8 = 0x80;
pub const REPORT_TRITON_PULSE: u8 = 0x81;
pub const REPORT_TRITON_COMMAND: u8 = 0x82;
pub const REPORT_TRITON_LFO_TONE: u8 = 0x83;
/// Output report stream configure (`[0x86, op, target, mode]`).
/// SAFETY NOTE: MUST ONLY be sent as an Output Report (`WriteFile`), NEVER inside
/// Feature Report `0x01`, where type `0x86` is factory reset!
pub const REPORT_TRITON_PCM_CONFIG: u8 = 0x86;
/// Output report de-interleaved stereo 8 kHz PCM data (64 bytes fixed).
pub const REPORT_TRITON_PCM_DATA: u8 = 0x88;

/// Steam Deck / SC1 Feature Report message IDs.
pub const FEATURE_ID_TRIGGER_HAPTIC_PULSE: u8 = 0x8F;
pub const FEATURE_ID_TRIGGER_HAPTIC_CMD: u8 = 0xEA;
/// Proteus / Nereid 2.4 GHz dongle Feature Report `0x01` wireless state query (`0xB4`).
pub const FEATURE_ID_DONGLE_WIRELESS_STATE: u8 = 0xB4;
/// `0xB4` response state byte: controller connected on this dongle slot.
pub const TRITON_WIRELESS_CONNECTED: u8 = 0x02;
/// `0xB4` response state byte: no controller connected on this dongle slot.
pub const TRITON_WIRELESS_DISCONNECTED: u8 = 0x01;

/// Triton `0x86` operations.
pub const TRITON_PCM_OP_DISABLE: u8 = 1;
pub const TRITON_PCM_OP_ENABLE: u8 = 2;

/// Triton `0x86` target IDs (distinct from `0x83` actuator indices!).
pub const TRITON_PCM_TARGET_GRIPS: u8 = 2; // INT_BOTH
pub const TRITON_PCM_TARGET_TRACKPADS: u8 = 5; // TP_BOTH

/// Triton `0x86` stream modes (8 kHz stereo).
pub const TRITON_PCM_MODE_8K_S16: u8 = 0;
pub const TRITON_PCM_MODE_8K_MULAW: u8 = 8;

/// Triton `0x83` per-actuator indices (index 2 is skipped by firmware).
pub const TRITON_ACTUATOR_LEFT_TRACKPAD: u8 = 0;
pub const TRITON_ACTUATOR_RIGHT_TRACKPAD: u8 = 1;
pub const TRITON_ACTUATOR_LEFT_GRIP: u8 = 3;
pub const TRITON_ACTUATOR_RIGHT_GRIP: u8 = 4;

/// Empirical Triton grip-to-trackpad pitch calibration ratio (SteamHapticsSinger / PadForge).
pub const TRITON_GRIP_PITCH_RATIO: f32 = 1.0239;

/// G.711 mu-law encoding of sample 0 (true silence; 0x00 decodes to negative full scale!).
pub const MULAW_SILENCE: u8 = 0xFF;

/// Stereo frames per 64-byte `0x88` packet.
pub const PCM_S16_FRAMES_PER_PACKET: usize = 15; // 30 bytes/ch, 1875 us @ 8 kHz
pub const PCM_MULAW_FRAMES_PER_PACKET: usize = 31; // 31 bytes/ch, 3875 us @ 8 kHz
/// Exact packet periods in microseconds at 8 kHz.
pub const PCM_S16_PERIOD_US: u64 = 1875;
pub const PCM_MULAW_PERIOD_US: u64 = 3875;

const IN_RATE: u32 = 48_000;
const OUT_PCM_RATE: u32 = 8_000;
const DECIMATE_6: usize = (IN_RATE / OUT_PCM_RATE) as usize; // 6
const DEFAULT_LPF_HZ: f32 = 250.0;
const DEFAULT_GAIN_DB: f32 = 8.0;
const DEFAULT_TONE_RATE_HZ: u32 = 125;
const RING_CAP: usize = 4096;
const RING_BACKLOG: usize = 2048;
/// Silence hangover before disarming `0x86` PCM stream (prevents underrun recovery bugs).
const PCM_HANGOVER_MS: u64 = 2000;
/// Minimum interval between `0x86` arm retries after a failure.
const PCM_ARM_RETRY_GAP_MS: u64 = 250;
/// Consecutive `0x86` arm failures before dropping `STREAMING` and re-enumerating.
const PCM_MAX_CONSECUTIVE_ARM_FAILS: u32 = 8;
/// Maximum pending 8 kHz frames buffered ahead of the overlapped write ring (40 ms).
const PCM_PENDING_CAP_FRAMES: usize = 320;
/// Steam Controller BLE safety cadence / resend interval (40 ms = 25 Hz).
const BLE_MIN_INTERVAL_MS: u64 = 40;
/// Soft-knee limiter parameters (matching `haptics.rs`).
const LIMITER_KNEE: f32 = 0.75;
const LIMITER_HEADROOM: f32 = 1.0 - LIMITER_KNEE;

/// User-selected Steam Controller haptics mode (`LARP_STEAM_HAPTICS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SteamHapticsMode {
    /// Disabled (default).
    Off,
    /// Automatic lane per transport: `0x86`/`0x88` PCM on USB/Puck, `0x83` tones on BLE,
    /// `0xEA` tones on Steam Deck.
    Auto,
    /// Force native `0x86`/`0x88` 8 kHz PCM streaming on Triton devices.
    ForcePcm,
    /// Force high-rate `0x83` (Triton) / `0xEA` (Deck) envelope+frequency LRA tone synthesis.
    ForceTone,
    /// Force `0x8F` (`ID_TRIGGER_HAPTIC_PULSE`) feature report pulses (Deck / SC1 compatibility).
    ForcePulse,
}

/// Which Triton actuator groups to arm for `0x86` PCM streaming (`LARP_STEAM_HAPTICS_TARGET`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PcmTargetMask {
    /// Both grip (`2`) and trackpad (`5`) pairs — matches TritonLib & PadForge 6.1.0.
    Both,
    /// Grip actuators only (`2` = `INT_BOTH`).
    GripsOnly,
    /// Trackpad actuators only (`5` = `TP_BOTH`).
    TrackpadsOnly,
}

impl PcmTargetMask {
    pub fn targets(self) -> &'static [u8] {
        match self {
            Self::Both => &[TRITON_PCM_TARGET_GRIPS, TRITON_PCM_TARGET_TRACKPADS],
            Self::GripsOnly => &[TRITON_PCM_TARGET_GRIPS],
            Self::TrackpadsOnly => &[TRITON_PCM_TARGET_TRACKPADS],
        }
    }
}

/// Hardware device class & wire transport derived from `(vid, pid)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SteamDeviceKind {
    /// Triton wired USB (`28DE:1302`): 8 kHz s16 PCM capable (`WriteFile`).
    TritonUsb,
    /// Triton Proteus / Nereid 2.4 GHz Puck (`28DE:1304` / `0x1305`): 8 kHz mu-law PCM (`WriteFile`).
    TritonPuck,
    /// Triton Bluetooth LE (`28DE:1303`): `0x83` LFO tones (`HidD_SetOutputReport`).
    TritonBle,
    /// Steam Deck LCD / OLED (`28DE:1205`): `0xEA` / `0x8F` Feature Reports (`HidD_SetFeature`).
    SteamDeck,
    /// Custom/future revision PID supplied via `LARP_STEAM_HID_PID`: defaults to mu-law PCM
    /// (`WriteFile`), safe on both USB and wireless dongles, or tone mode if requested.
    CustomTriton,
}

/// Wire lane actively driving the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActiveLane {
    TritonPcmS16,
    TritonPcmMuLaw,
    TritonLfoTone,
    DeckHapticCmd,
    DeckHapticPulse,
}

impl ActiveLane {
    pub fn is_pcm(self) -> bool {
        matches!(self, Self::TritonPcmS16 | Self::TritonPcmMuLaw)
    }

    pub fn pcm_mode_byte(self) -> Option<u8> {
        match self {
            Self::TritonPcmS16 => Some(TRITON_PCM_MODE_8K_S16),
            Self::TritonPcmMuLaw => Some(TRITON_PCM_MODE_8K_MULAW),
            _ => None,
        }
    }

    pub fn pcm_frames_per_packet(self) -> usize {
        match self {
            Self::TritonPcmS16 => PCM_S16_FRAMES_PER_PACKET,
            Self::TritonPcmMuLaw => PCM_MULAW_FRAMES_PER_PACKET,
            _ => 0,
        }
    }

    pub fn pcm_period_us(self) -> u64 {
        match self {
            Self::TritonPcmS16 => PCM_S16_PERIOD_US,
            Self::TritonPcmMuLaw => PCM_MULAW_PERIOD_US,
            _ => 0,
        }
    }
}

/// Optional explicit `(vid, pid)` override parsed from `LARP_STEAM_HID_PID`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HidPidOverride {
    pub vid: u16,
    pub pid: u16,
}

/// Parses `LARP_STEAM_HAPTICS` (`0`/`off` default; `1`/`on`/`auto`, `pcm`, `tone`, `pulse`).
pub fn parse_mode(raw: Option<&str>) -> SteamHapticsMode {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "0" | "off" | "false" | "no") => SteamHapticsMode::Off,
        Some("1" | "on" | "true" | "yes" | "auto") => SteamHapticsMode::Auto,
        Some("pcm" | "8k" | "raw") => SteamHapticsMode::ForcePcm,
        Some("tone" | "lfo" | "0x83" | "0xea" | "ea") => SteamHapticsMode::ForceTone,
        Some("pulse" | "0x8f" | "8f") => SteamHapticsMode::ForcePulse,
        Some(_) => SteamHapticsMode::Auto,
    }
}

/// Parses `LARP_STEAM_HID_PID`: accepts `1304`, `0x1304`, `28DE:1304`, or `0x28DE:0x1304`.
pub fn parse_hid_pid(raw: Option<&str>) -> Option<HidPidOverride> {
    let s = raw?.trim();
    if s.is_empty() {
        return None;
    }
    let parse_hex = |part: &str| -> Option<u16> {
        let p = part.trim();
        let hex = p.strip_prefix("0x").or_else(|| p.strip_prefix("0X")).unwrap_or(p);
        u16::from_str_radix(hex, 16).ok()
    };
    if let Some((v, p)) = s.split_once(':') {
        Some(HidPidOverride {
            vid: parse_hex(v)?,
            pid: parse_hex(p)?,
        })
    } else {
        Some(HidPidOverride {
            vid: VALVE_VID,
            pid: parse_hex(s)?,
        })
    }
}

/// Parses `LARP_STEAM_HAPTICS_LPF_HZ` (clamped `80..=1500` Hz, default `250.0` Hz).
pub fn parse_lpf_hz(raw: Option<&str>) -> f32 {
    raw.and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(80.0, 1500.0))
        .unwrap_or(DEFAULT_LPF_HZ)
}

/// Parses `PadHaptics` gain in dB: `LARP_STEAM_HAPTICS_GAIN_DB` > `LARP_HAPTICS_GAIN_DB` > `+8.0 dB`
/// default (clamped `-24.0..=24.0` dB).
pub fn parse_gain_db(steam_raw: Option<&str>, shared_raw: Option<&str>) -> f32 {
    let parse_one = |raw: Option<&str>| {
        raw.and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(-24.0, 24.0))
    };
    parse_one(steam_raw)
        .or_else(|| parse_one(shared_raw))
        .unwrap_or(DEFAULT_GAIN_DB)
}

/// Extracts the 0-based Proteus/Nereid dongle slot from a lowercased Windows HID path
/// (`mi_02` -> 0, `mi_03` -> 1, `mi_04` -> 2, `mi_05` -> 3).
pub fn parse_puck_slot_from_path(path_lower: &str) -> Option<u8> {
    if path_lower.contains("mi_02") {
        Some(0)
    } else if path_lower.contains("mi_03") {
        Some(1)
    } else if path_lower.contains("mi_04") {
        Some(2)
    } else if path_lower.contains("mi_05") {
        Some(3)
    } else {
        None
    }
}

/// Encodes a Feature Report `0x01` `0xB4` (`DONGLE_GET_WIRELESS_STATE`) query.
pub fn encode_puck_wireless_state_query(feature_len: usize) -> Vec<u8> {
    let mut buf = vec![0u8; feature_len.max(65)];
    buf[0] = 0x01;
    buf[1] = FEATURE_ID_DONGLE_WIRELESS_STATE;
    buf[2] = 0x00;
    buf
}

/// Parses a Feature Report `0x01` response to `0xB4` (`DONGLE_GET_WIRELESS_STATE`):
/// returns `Some(true)` if connected (`0x02`), `Some(false)` if disconnected (`0x01`),
/// or `None` if the response does not match `0xB4`.
pub fn parse_puck_wireless_state(report: &[u8]) -> Option<bool> {
    if report.len() < 4 || report[1] != FEATURE_ID_DONGLE_WIRELESS_STATE || report[2] < 1 {
        return None;
    }
    match report[3] {
        TRITON_WIRELESS_CONNECTED => Some(true),
        TRITON_WIRELESS_DISCONNECTED => Some(false),
        _ => None,
    }
}

/// Parses `LARP_STEAM_HAPTICS_TARGET` (`both`, `grips`, `trackpads`).
pub fn parse_target_mask(raw: Option<&str>) -> PcmTargetMask {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("grips" | "grip" | "internal" | "2") => PcmTargetMask::GripsOnly,
        Some("trackpads" | "trackpad" | "pads" | "tp" | "5") => PcmTargetMask::TrackpadsOnly,
        _ => PcmTargetMask::Both,
    }
}

/// Parses `LARP_STEAM_HAPTICS_RATE_HZ` (clamped `25..=250` Hz, default `125` Hz).
pub fn parse_tone_rate_hz(raw: Option<&str>) -> u32 {
    raw.and_then(|s| s.trim().parse::<u32>().ok())
        .map(|v| v.clamp(25, 250))
        .unwrap_or(DEFAULT_TONE_RATE_HZ)
}

/// Classifies a `(vid, pid)` pair, honoring an optional `LARP_STEAM_HID_PID` override.
pub fn classify_device(
    vid: u16,
    pid: u16,
    override_id: Option<HidPidOverride>,
) -> Option<SteamDeviceKind> {
    if let Some(ov) = override_id {
        if vid != ov.vid || pid != ov.pid {
            return None;
        }
        return Some(match (vid, pid) {
            (VALVE_VID, PID_TRITON_USB) => SteamDeviceKind::TritonUsb,
            (VALVE_VID, PID_TRITON_PROTEUS | PID_TRITON_NEREID) => SteamDeviceKind::TritonPuck,
            (VALVE_VID, PID_TRITON_BLE) => SteamDeviceKind::TritonBle,
            (VALVE_VID, PID_STEAM_DECK) => SteamDeviceKind::SteamDeck,
            _ => SteamDeviceKind::CustomTriton,
        });
    }
    if vid != VALVE_VID {
        return None;
    }
    match pid {
        PID_TRITON_USB => Some(SteamDeviceKind::TritonUsb),
        PID_TRITON_PROTEUS | PID_TRITON_NEREID => Some(SteamDeviceKind::TritonPuck),
        PID_TRITON_BLE => Some(SteamDeviceKind::TritonBle),
        PID_STEAM_DECK => Some(SteamDeviceKind::SteamDeck),
        _ => None,
    }
}

/// Selects the wire lane for a device class and requested mode.
pub fn select_lane(kind: SteamDeviceKind, mode: SteamHapticsMode) -> ActiveLane {
    match (kind, mode) {
        (SteamDeviceKind::SteamDeck, SteamHapticsMode::ForcePulse) => ActiveLane::DeckHapticPulse,
        (SteamDeviceKind::SteamDeck, _) => ActiveLane::DeckHapticCmd,
        (SteamDeviceKind::TritonBle, _) => ActiveLane::TritonLfoTone,
        (_, SteamHapticsMode::ForceTone) => ActiveLane::TritonLfoTone,
        (_, SteamHapticsMode::ForcePulse) => ActiveLane::DeckHapticPulse,
        (SteamDeviceKind::TritonUsb, SteamHapticsMode::Auto | SteamHapticsMode::ForcePcm) => {
            ActiveLane::TritonPcmS16
        }
        (
            SteamDeviceKind::TritonPuck | SteamDeviceKind::CustomTriton,
            SteamHapticsMode::Auto | SteamHapticsMode::ForcePcm,
        ) => ActiveLane::TritonPcmMuLaw,
        (_, SteamHapticsMode::Off) => ActiveLane::TritonLfoTone,
    }
}

// ---------------------------------------------------------------------------
// Global state & hooks interface
// ---------------------------------------------------------------------------

static ENABLED_CACHED: AtomicBool = AtomicBool::new(false);
static CAPTURING: AtomicBool = AtomicBool::new(false);
static STREAMING: AtomicBool = AtomicBool::new(false);
static STOPPING: AtomicBool = AtomicBool::new(false);
static WORKER_STARTED: AtomicBool = AtomicBool::new(false);
static LOGGED_FIRST_RUMBLE: AtomicBool = AtomicBool::new(false);
static LOGGED_FIRST_PAD_HAPTICS: AtomicBool = AtomicBool::new(false);

/// Packed 4-motor Xbox `SetRumbleState` levels: 4 x u16 `(low, high, left_trig, right_trig)`.
static RUMBLE_4: AtomicU64 = AtomicU64::new(0);
/// Gain linear multiplier (shared with `LARP_HAPTICS_GAIN_DB`, default +8 dB).
static GAIN_BITS: AtomicU32 = AtomicU32::new(0x4020_c49c); // ~2.5119 (+8 dB)
/// Dedicated 48 kHz stereo ring for Steam Controller haptics (decoupled from DualSense ring).
static STEAM_RING: Mutex<Option<StereoRing>> = Mutex::new(None);

struct StereoRing {
    buf: Vec<[f32; 2]>,
    read: usize,
    write: usize,
    len: usize,
}

impl StereoRing {
    fn new(cap: usize) -> Self {
        Self {
            buf: vec![[0.0; 2]; cap],
            read: 0,
            write: 0,
            len: 0,
        }
    }

    fn clear(&mut self) {
        self.read = 0;
        self.write = 0;
        self.len = 0;
    }

    fn push(&mut self, left: &[f32], right: &[f32]) {
        let cap = self.buf.len();
        let n = left.len().min(right.len());
        for i in 0..n {
            if self.len == cap {
                self.read = (self.read + 1) % cap;
                self.len -= 1;
            }
            self.buf[self.write] = [left[i], right[i]];
            self.write = (self.write + 1) % cap;
            self.len += 1;
        }
    }

    fn trim(&mut self, keep: usize) {
        if self.len > keep {
            let drop = self.len - keep;
            self.read = (self.read + drop) % self.buf.len();
            self.len = keep;
        }
    }

    fn pop_into(&mut self, out: &mut [[f32; 2]]) -> usize {
        let take = out.len().min(self.len);
        let cap = self.buf.len();
        for dst in &mut out[..take] {
            *dst = self.buf[self.read];
            self.read = (self.read + 1) % cap;
        }
        self.len -= take;
        take
    }
}

/// Returns `true` when `LARP_STEAM_HAPTICS` is opted in.
pub fn enabled() -> bool {
    parse_mode(std::env::var("LARP_STEAM_HAPTICS").ok().as_deref()) != SteamHapticsMode::Off
}

/// Returns `true` when the Steam Controller haptics ring is actively accepting
/// `PadHaptics` mixer frames from `haptics.rs`.
pub(super) fn is_capturing() -> bool {
    CAPTURING.load(Ordering::Acquire) && !STOPPING.load(Ordering::Acquire)
}

/// Returns `true` while a Steam Controller / Steam Deck HID handle is actively
/// open and streaming fused haptics (signals `gameinput.rs` to suppress redundant
/// `XInputSetState` rumble so Steam Input never races with our native HID stream).
pub fn is_streaming() -> bool {
    STREAMING.load(Ordering::Acquire)
}

/// Called from `haptics::capture()` on the title's mixer thread with each
/// 256-sample 48 kHz stereo `PadHaptics` frame.
pub(super) fn push_pad_haptics(left: &[f32], right: &[f32]) {
    if !is_capturing() {
        return;
    }
    let mut guard = STEAM_RING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(ring) = guard.as_mut() {
        ring.push(left, right);
    }
}

/// Packs and stores all 4 Xbox `SetRumbleState` motors for lock-free fusion into
/// the Steam Controller LRA stream.
pub(super) fn set_rumble(low: f32, high: f32, left_trigger: f32, right_trigger: f32) {
    let q = |v: f32| -> u64 {
        if v.is_finite() {
            (v.clamp(0.0, 1.0) * f32::from(u16::MAX)) as u64
        } else {
            0
        }
    };
    let packed = q(low) | (q(high) << 16) | (q(left_trigger) << 32) | (q(right_trigger) << 48);
    RUMBLE_4.store(packed, Ordering::Relaxed);
    if packed != 0
        && ENABLED_CACHED.load(Ordering::Relaxed)
        && !LOGGED_FIRST_RUMBLE.swap(true, Ordering::Relaxed)
    {
        tracing::info!(
            low = format_args!("{:.3}", low),
            high = format_args!("{:.3}", high),
            left_trigger = format_args!("{:.3}", left_trigger),
            right_trigger = format_args!("{:.3}", right_trigger),
            "steam_haptics: first non-zero SetRumbleState"
        );
    }
}

fn load_rumble_4() -> (f32, f32, f32, f32) {
    let p = RUMBLE_4.load(Ordering::Relaxed);
    let inv = 1.0 / f32::from(u16::MAX);
    (
        ((p & 0xFFFF) as f32) * inv,
        (((p >> 16) & 0xFFFF) as f32) * inv,
        (((p >> 32) & 0xFFFF) as f32) * inv,
        (((p >> 48) & 0xFFFF) as f32) * inv,
    )
}

/// Starts the Steam Controller haptics worker thread if `LARP_STEAM_HAPTICS` is enabled.
/// Safe to call unconditionally at startup (no-op when disabled).
#[cfg(windows)]
pub(super) fn install() {
    let mode = parse_mode(std::env::var("LARP_STEAM_HAPTICS").ok().as_deref());
    if mode == SteamHapticsMode::Off {
        ENABLED_CACHED.store(false, Ordering::Release);
        return;
    }
    ENABLED_CACHED.store(true, Ordering::Release);
    if STOPPING.load(Ordering::Acquire) || WORKER_STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    let db = parse_gain_db(
        std::env::var("LARP_STEAM_HAPTICS_GAIN_DB").ok().as_deref(),
        std::env::var("LARP_HAPTICS_GAIN_DB").ok().as_deref(),
    );
    GAIN_BITS.store(10.0f32.powf(db / 20.0).to_bits(), Ordering::Relaxed);
    {
        let mut guard = STEAM_RING.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(StereoRing::new(RING_CAP));
    }
    CAPTURING.store(true, Ordering::Release);
    if let Err(e) = std::thread::Builder::new()
        .name("larp-steam-haptics".into())
        .spawn(move || win_hid::run(mode))
    {
        CAPTURING.store(false, Ordering::Release);
        WORKER_STARTED.store(false, Ordering::Release);
        tracing::warn!(error = %e, "steam_haptics: worker thread did not start");
    } else {
        tracing::info!(
            ?mode,
            lpf_hz = parse_lpf_hz(std::env::var("LARP_STEAM_HAPTICS_LPF_HZ").ok().as_deref()),
            gain_db = format_args!("{db:.1}"),
            rumble_mix = format_args!("{:.2}", super::haptics::rumble_mix()),
            "steam_haptics: enabled (48 kHz PadHaptics + 4-motor rumble -> Steam Controller dual LRA)"
        );
    }
}

/// Stops Steam Controller haptics cleanly and disarms actuators on process exit.
#[cfg(windows)]
pub(super) fn stop() {
    STOPPING.store(true, Ordering::Release);
    CAPTURING.store(false, Ordering::Release);
    STREAMING.store(false, Ordering::Release);
    RUMBLE_4.store(0, Ordering::Relaxed);
    if let Some(ring) = STEAM_RING.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        ring.clear();
    }
}

// ---------------------------------------------------------------------------
// Pure DSP: Soft Limiter, 4-Motor Fusion, 4th-Order Butterworth LPF,
// 6:1 Downsampler, G.711 mu-law, and Envelope+Frequency LRA Synthesizer
// ---------------------------------------------------------------------------

/// C1-continuous `tanh` soft-knee limiter matching `haptics.rs`.
#[inline]
pub fn soft_limit(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let ax = x.abs();
    if ax <= LIMITER_KNEE {
        x
    } else {
        x.signum() * (LIMITER_KNEE + LIMITER_HEADROOM * ((ax - LIMITER_KNEE) / LIMITER_HEADROOM).tanh())
    }
}

/// Converts a normalized `[-1.0, 1.0]` float sample to signed 16-bit PCM,
/// turning NaN/Inf into silence (`0`) and clamping to `[-32767, 32767]`.
#[inline]
pub fn float_to_s16(sample: f32) -> i16 {
    if !sample.is_finite() {
        return 0;
    }
    (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16
}

/// Standard Sun / ITU-T G.711 mu-law encoder (bias `0x84`, clip `32635`,
/// complemented output). Clamps `-32768` to `-32767` before negation to prevent
/// signed overflow.
///
/// Golden vectors:
/// - `0` -> `0xFF` (silence)
/// - `+32767` -> `0x80` (+full scale)
/// - `-32767` / `-32768` -> `0x00` (-full scale)
#[inline]
pub fn encode_mulaw(sample: i16) -> u8 {
    const BIAS: i32 = 0x84;
    const CLIP: i32 = 32635;

    let mut s = i32::from(sample).clamp(-32767, 32767);
    let sign = if s < 0 {
        s = -s;
        0x80u8
    } else {
        0x00u8
    };
    if s > CLIP {
        s = CLIP;
    }
    s += BIAS;

    let mut exponent = 7u8;
    let mut mask = 0x4000i32;
    while exponent > 0 && (s & mask) == 0 {
        exponent -= 1;
        mask >>= 1;
    }
    let mantissa = ((s >> (exponent + 3)) & 0x0F) as u8;
    !(sign | (exponent << 4) | mantissa)
}

/// 4-motor Xbox `SetRumbleState(low, high, left_trigger, right_trigger)` waveform
/// synthesizer fused with 48 kHz stereo `PadHaptics` PCM via sidechain ducking.
pub struct SteamRumbleFusion {
    phase_low: f32,
    phase_high: f32,
    phase_lt: f32,
    phase_rt: f32,
    env_low: f32,
    env_high: f32,
    env_lt: f32,
    env_rt: f32,
    pad_env: f32,
}

impl SteamRumbleFusion {
    pub fn new() -> Self {
        Self {
            phase_low: 0.0,
            phase_high: 0.0,
            phase_lt: 0.0,
            phase_rt: 0.0,
            env_low: 0.0,
            env_high: 0.0,
            env_lt: 0.0,
            env_rt: 0.0,
            pad_env: 0.0,
        }
    }

    /// Fuses one 48 kHz stereo `PadHaptics` sample with all 4 Xbox rumble motors.
    #[inline]
    pub fn process_sample(
        &mut self,
        pad_l: f32,
        pad_r: f32,
        target_low: f32,
        target_high: f32,
        target_lt: f32,
        target_rt: f32,
        mix: f32,
    ) -> [f32; 2] {
        // Envelope coefficients at 48 kHz: 4 ms attack, 18 ms release for main motors;
        // snappier 3 ms attack / 14 ms release for impulse triggers.
        const ATTACK: f32 = 1.0 / (0.004 * IN_RATE as f32);
        const RELEASE: f32 = 1.0 / (0.018 * IN_RATE as f32);
        const TRIG_ATTACK: f32 = 1.0 / (0.003 * IN_RATE as f32);
        const TRIG_RELEASE: f32 = 1.0 / (0.014 * IN_RATE as f32);
        const PAD_ATTACK: f32 = 1.0 / (0.002 * IN_RATE as f32);
        const PAD_RELEASE: f32 = 1.0 / (0.040 * IN_RATE as f32);

        let follow = |env: &mut f32, target: f32, atk: f32, rel: f32| {
            let alpha = if target > *env { atk } else { rel };
            *env += (target - *env) * alpha;
            if *env < 1e-4 {
                *env = 0.0;
            }
        };
        follow(&mut self.env_low, target_low, ATTACK, RELEASE);
        follow(&mut self.env_high, target_high, ATTACK, RELEASE);
        follow(&mut self.env_lt, target_lt, TRIG_ATTACK, TRIG_RELEASE);
        follow(&mut self.env_rt, target_rt, TRIG_ATTACK, TRIG_RELEASE);

        let pad_peak = pad_l.abs().max(pad_r.abs());
        let pad_alpha = if pad_peak > self.pad_env {
            PAD_ATTACK
        } else {
            PAD_RELEASE
        };
        self.pad_env += (pad_peak - self.pad_env) * pad_alpha;

        if mix <= 0.0
            || (self.env_low == 0.0
                && self.env_high == 0.0
                && self.env_lt == 0.0
                && self.env_rt == 0.0)
        {
            return [soft_limit(pad_l), soft_limit(pad_r)];
        }

        let duck = (1.0 - (self.pad_env * 1.4).min(0.60)).max(0.40);
        let inv_sr = 1.0 / IN_RATE as f32;

        // Low motor: 52..68 Hz warm fundamental + 2nd harmonic punch
        let f_low = 52.0 + 16.0 * self.env_low;
        self.phase_low = (self.phase_low + f_low * inv_sr).fract();
        let w_low =
            (self.phase_low * TAU).sin() * 0.78 + (self.phase_low * 2.0 * TAU).sin() * 0.22;

        // High motor: 145..185 Hz crisp LRA texture
        let f_high = 145.0 + 40.0 * self.env_high;
        self.phase_high = (self.phase_high + f_high * inv_sr).fract();
        let w_high =
            (self.phase_high * TAU).sin() * 0.85 + (self.phase_high * 0.5 * TAU).sin() * 0.15;

        // Left impulse trigger: 95..135 Hz localized left tactile pulse (braking/ABS/gun recoil)
        let f_lt = 95.0 + 40.0 * self.env_lt;
        self.phase_lt = (self.phase_lt + f_lt * inv_sr).fract();
        let w_lt = (self.phase_lt * TAU).sin();

        // Right impulse trigger: 110..155 Hz localized right tactile pulse (throttle/gun trigger)
        let f_rt = 110.0 + 45.0 * self.env_rt;
        self.phase_rt = (self.phase_rt + f_rt * inv_sr).fract();
        let w_rt = (self.phase_rt * TAU).sin();

        let s_low = self.env_low * w_low;
        let s_high = self.env_high * w_high;
        let s_lt = self.env_lt * w_lt * 0.70;
        let s_rt = self.env_rt * w_rt * 0.70;

        let scale = mix * duck;
        let synth_l = (s_low * 1.0 + s_high * 0.80 + s_lt * 1.0 + s_rt * 0.15) * scale;
        let synth_r = (s_low * 0.85 + s_high * 1.0 + s_lt * 0.15 + s_rt * 1.0) * scale;

        [soft_limit(pad_l + synth_l), soft_limit(pad_r + synth_r)]
    }
}

/// One Direct Form II Transposed RBJ low-pass biquad section.
#[derive(Clone, Copy, Debug)]
struct BiquadLpf {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl BiquadLpf {
    fn new(sample_rate: f32, cutoff_hz: f32, q: f32) -> Self {
        let w0 = TAU * cutoff_hz / sample_rate;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q);
        let a0 = 1.0 + alpha;
        let b0 = ((1.0 - cos_w0) * 0.5) / a0;
        let b1 = (1.0 - cos_w0) / a0;
        let b2 = b0;
        let a1 = (-2.0 * cos_w0) / a0;
        let a2 = (1.0 - alpha) / a0;
        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// 4th-order Butterworth stereo low-pass filter (two cascaded RBJ biquads per
/// channel with standard Butterworth Q split `0.5411961` and `1.3065630`).
/// Attenuates by `-3 dB` at `cutoff_hz` and `~-24 dB/octave` above it.
pub struct Butterworth4Stereo {
    l1: BiquadLpf,
    l2: BiquadLpf,
    r1: BiquadLpf,
    r2: BiquadLpf,
}

impl Butterworth4Stereo {
    const Q1: f32 = 0.5411961;
    const Q2: f32 = 1.3065630;

    pub fn new(sample_rate: f32, cutoff_hz: f32) -> Self {
        let fc = cutoff_hz.clamp(40.0, sample_rate * 0.40);
        Self {
            l1: BiquadLpf::new(sample_rate, fc, Self::Q1),
            l2: BiquadLpf::new(sample_rate, fc, Self::Q2),
            r1: BiquadLpf::new(sample_rate, fc, Self::Q1),
            r2: BiquadLpf::new(sample_rate, fc, Self::Q2),
        }
    }

    #[inline]
    pub fn process(&mut self, sample: [f32; 2]) -> [f32; 2] {
        let l = self.l2.process(self.l1.process(sample[0]));
        let r = self.r2.process(self.r1.process(sample[1]));
        [l, r]
    }

    pub fn reset(&mut self) {
        self.l1.reset();
        self.l2.reset();
        self.r1.reset();
        self.r2.reset();
    }
}

/// Complete 48 kHz -> 8 kHz stereo PCM preparation chain for Triton native PCM
/// (`Butterworth4Stereo` anti-aliasing + actuator cutoff -> exact 6:1 decimation -> s16).
pub struct TritonPcmDownsampler {
    lpf: Butterworth4Stereo,
    accum: [f32; 2],
    count: usize,
}

impl TritonPcmDownsampler {
    pub fn new(cutoff_hz: f32) -> Self {
        Self {
            lpf: Butterworth4Stereo::new(IN_RATE as f32, cutoff_hz),
            accum: [0.0; 2],
            count: 0,
        }
    }

    /// Runs one 48 kHz stereo sample through the 4th-order Butterworth LPF.
    #[inline]
    pub fn filter_sample(&mut self, sample: [f32; 2]) -> [f32; 2] {
        self.lpf.process(sample)
    }

    /// Decimates an already band-limited 48 kHz stereo block 6:1 to 8 kHz `i16`
    /// frames without applying the LPF a second time.
    pub fn decimate_block(
        &mut self,
        input: &[[f32; 2]],
        out: &mut VecDeque<[i16; 2]>,
    ) -> (usize, bool) {
        let mut produced = 0;
        let mut audible = false;
        for &f in input {
            self.accum[0] += f[0];
            self.accum[1] += f[1];
            self.count += 1;
            if self.count == DECIMATE_6 {
                let l = float_to_s16(self.accum[0] * (1.0 / DECIMATE_6 as f32));
                let r = float_to_s16(self.accum[1] * (1.0 / DECIMATE_6 as f32));
                self.accum = [0.0; 2];
                self.count = 0;
                if l.unsigned_abs() >= 32 || r.unsigned_abs() >= 32 {
                    audible = true;
                }
                if out.len() >= PCM_PENDING_CAP_FRAMES {
                    out.pop_front();
                }
                out.push_back([l, r]);
                produced += 1;
            }
        }
        (produced, audible)
    }

    /// Processes a block of 48 kHz stereo float frames, appending 8 kHz stereo
    /// `i16` frames to `out`. Returns `(frames_produced, audible)` where `audible`
    /// is true if any emitted sample exceeds the silence noise floor (`>= 32` LSB).
    pub fn process_block(&mut self, input: &[[f32; 2]], out: &mut VecDeque<[i16; 2]>) -> (usize, bool) {
        let mut produced = 0;
        let mut audible = false;
        for &frame in input {
            let f = self.lpf.process(frame);
            self.accum[0] += f[0];
            self.accum[1] += f[1];
            self.count += 1;
            if self.count == DECIMATE_6 {
                let l = float_to_s16(self.accum[0] * (1.0 / DECIMATE_6 as f32));
                let r = float_to_s16(self.accum[1] * (1.0 / DECIMATE_6 as f32));
                self.accum = [0.0; 2];
                self.count = 0;
                if l.unsigned_abs() >= 32 || r.unsigned_abs() >= 32 {
                    audible = true;
                }
                if out.len() >= PCM_PENDING_CAP_FRAMES {
                    out.pop_front();
                }
                out.push_back([l, r]);
                produced += 1;
            }
        }
        (produced, audible)
    }

    pub fn reset(&mut self) {
        self.lpf.reset();
        self.accum = [0.0; 2];
        self.count = 0;
    }
}

// ---------------------------------------------------------------------------
// Wire Encoders: Triton 0x86 / 0x88 / 0x83 / 0x80 & Steam Deck 0xEA / 0x8F
// ---------------------------------------------------------------------------

/// Encodes a Triton `0x86` PCM stream configure **Output Report** (`[0x86, op, target, mode]`)
/// padded with zeros to `report_len` (minimum 4, typically 64).
///
/// NEVER send this buffer via `HidD_SetFeature` (feature `0x01` + `0x86` is factory reset).
pub fn encode_triton_pcm_config(op: u8, target: u8, mode: u8, report_len: usize) -> Vec<u8> {
    let len = report_len.max(4);
    let mut buf = vec![0u8; len];
    buf[0] = REPORT_TRITON_PCM_CONFIG;
    buf[1] = op;
    buf[2] = target;
    buf[3] = mode;
    buf
}

/// Encodes a fixed 64-byte Triton `0x88` de-interleaved stereo 8 kHz s16 PCM packet
/// (15 stereo frames, 30 bytes per channel). Right channel ALWAYS starts at offset 33.
/// Short slices are zero-padded (`0x00`) while keeping `buf[1] = 30`.
pub fn encode_triton_pcm_s16_packet(frames: &[[i16; 2]]) -> [u8; 64] {
    let mut buf = [0u8; 64];
    buf[0] = REPORT_TRITON_PCM_DATA;
    buf[1] = (PCM_S16_FRAMES_PER_PACKET * 2) as u8; // 30
    let count = frames.len().min(PCM_S16_FRAMES_PER_PACKET);
    for (i, &[l, r]) in frames[..count].iter().enumerate() {
        let lb = l.to_le_bytes();
        let rb = r.to_le_bytes();
        buf[2 + i * 2] = lb[0];
        buf[2 + i * 2 + 1] = lb[1];
        buf[33 + i * 2] = rb[0];
        buf[33 + i * 2 + 1] = rb[1];
    }
    buf
}

/// Encodes a fixed 64-byte Triton `0x88` de-interleaved stereo 8 kHz G.711 mu-law
/// PCM packet (31 stereo frames, 31 bytes per channel). Right channel ALWAYS starts
/// at offset 33. Short slices are padded with `MULAW_SILENCE` (`0xFF`) — never `0x00`,
/// which decodes to negative full scale and clicks.
pub fn encode_triton_pcm_mulaw_packet(frames: &[[i16; 2]]) -> [u8; 64] {
    let mut buf = [MULAW_SILENCE; 64];
    buf[0] = REPORT_TRITON_PCM_DATA;
    buf[1] = PCM_MULAW_FRAMES_PER_PACKET as u8; // 31
    let count = frames.len().min(PCM_MULAW_FRAMES_PER_PACKET);
    for (i, &[l, r]) in frames[..count].iter().enumerate() {
        buf[2 + i] = encode_mulaw(l);
        buf[33 + i] = encode_mulaw(r);
    }
    buf
}

/// Converts normalized amplitude `[0.0, 1.0]` to signed dB (`0 dB` = unity,
/// `20 * log10(amp)` below, floored at `-40 dB`, never positive). Returns `None`
/// below the `-40 dB` silence gate (`amp < 0.01`).
pub fn amp_to_gain_db(amp: f32) -> Option<i8> {
    if !amp.is_finite() || amp < 0.01 {
        return None;
    }
    let clamped = amp.min(1.0);
    let db = (20.0 * clamped.log10()).round().clamp(-40.0, 0.0) as i8;
    Some(db)
}

/// Encodes a Triton `0x83` (`MsgHapticLfoTone`, 10-byte payload) Output Report,
/// padded to `report_len` (minimum 10, typically 64).
pub fn encode_triton_lfo_tone(
    actuator_id: u8,
    gain_db: i8,
    freq_hz: u16,
    duration_ms: u16,
    lfo_freq: u16,
    lfo_depth: u8,
    report_len: usize,
) -> Vec<u8> {
    let len = report_len.max(10);
    let mut buf = vec![0u8; len];
    buf[0] = REPORT_TRITON_LFO_TONE;
    buf[1] = actuator_id;
    buf[2] = gain_db as u8;
    buf[3..5].copy_from_slice(&freq_hz.to_le_bytes());
    buf[5..7].copy_from_slice(&duration_ms.to_le_bytes());
    buf[7..9].copy_from_slice(&lfo_freq.to_le_bytes());
    buf[9] = lfo_depth;
    buf
}

/// Encodes the Triton `0x83` stop command (`gain = 0x80` = `-128 dB`, `dur = 0x8000`).
pub fn encode_triton_lfo_stop(actuator_id: u8, report_len: usize) -> Vec<u8> {
    let len = report_len.max(10);
    let mut buf = vec![0u8; len];
    buf[0] = REPORT_TRITON_LFO_TONE;
    buf[1] = actuator_id;
    buf[2] = 0x80;
    buf[6] = 0x80;
    buf
}

/// Encodes the Triton `0x80` zero-rumble clear report (10 bytes, padded to `report_len`),
/// sent before the first `0x83` arm over BLE to prevent firmware wedging.
pub fn encode_triton_rumble_clear(report_len: usize) -> Vec<u8> {
    let len = report_len.max(10);
    let mut buf = vec![0u8; len];
    buf[0] = REPORT_TRITON_RUMBLE;
    buf
}

/// Encodes a Steam Deck `0xEA` (`ID_TRIGGER_HAPTIC_CMD`) 65-byte Windows HID Feature Report
/// (`buf[0] = 0x00` report ID prefix, `buf[1] = 0xEA`, `buf[2] = 0x0E`).
/// `side`: `0x01` = Left, `0x02` = Right, `0x03` = Both.
/// `cmd`: `0` = Off, `3` = Tone (`HAPTIC_TYPE_TONE`).
pub fn encode_deck_haptic_cmd(
    side: u8,
    cmd: u8,
    gain_db: i8,
    freq_hz: u16,
    duration_ms: i16,
    lfo_freq: u16,
    lfo_depth: u8,
) -> [u8; 65] {
    let mut buf = [0u8; 65];
    buf[0] = 0x00; // Windows HidD_SetFeature report ID 0
    buf[1] = FEATURE_ID_TRIGGER_HAPTIC_CMD;
    buf[2] = 14; // MsgTriggerHaptic active bytes through lfo_depth
    buf[3] = side;
    buf[4] = cmd;
    buf[5] = 0; // ui_intensity = HAPTIC_INTENSITY_SYSTEM
    buf[6] = gain_db as u8;
    buf[7..9].copy_from_slice(&freq_hz.to_le_bytes());
    buf[9..11].copy_from_slice(&duration_ms.to_le_bytes());
    // buf[11..13] = noise_intensity (0)
    buf[13..15].copy_from_slice(&lfo_freq.to_le_bytes());
    buf[15] = lfo_depth;
    buf
}

/// Encodes a Steam Deck / SC1 `0x8F` (`ID_TRIGGER_HAPTIC_PULSE`) 65-byte Windows HID
/// Feature Report (`which_pad`: `0` = Right, `1` = Left).
pub fn encode_haptic_pulse_feature(
    which_pad: u8,
    pulse_us: u16,
    interval_us: u16,
    repeat_count: u16,
) -> [u8; 65] {
    let mut buf = [0u8; 65];
    buf[0] = 0x00;
    buf[1] = FEATURE_ID_TRIGGER_HAPTIC_PULSE;
    buf[2] = 7;
    buf[3] = which_pad;
    buf[4..6].copy_from_slice(&pulse_us.to_le_bytes());
    buf[6..8].copy_from_slice(&interval_us.to_le_bytes());
    buf[8..10].copy_from_slice(&repeat_count.to_le_bytes());
    buf
}

// ---------------------------------------------------------------------------
// 48 kHz PCM -> High-Rate LRA Tone / Pulse Synthesizer (BLE, Deck, or Forced Tone)
// ---------------------------------------------------------------------------

/// Analyzed per-channel haptic parameters for one synthesis frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChannelLraFrame {
    /// Active amplitude `[0.0, 1.0]` after envelope + transient onset shaping.
    pub amplitude: f32,
    /// Estimated dominant tactile frequency in Hz (`55..=260` Hz).
    pub freq_hz: u16,
    /// Signed dB gain (`-40..=0`), or `None` when silent.
    pub gain_db: Option<i8>,
    /// True when a sharp transient onset (gunshot, impact, footstep) was detected.
    pub transient: bool,
}

/// Stateful per-channel analyzer converting 48 kHz PCM blocks into smooth LRA
/// `(amplitude, freq_hz, gain_db, transient)` commands at 25–250 Hz cadence.
struct ChannelAnalyzer {
    hp_prev_in: f32,
    hp_prev_out: f32,
    lp_state: f32,
    prev_sign: bool,
    running_rms: f32,
    smooth_freq: f32,
}

impl ChannelAnalyzer {
    fn new() -> Self {
        Self {
            hp_prev_in: 0.0,
            hp_prev_out: 0.0,
            lp_state: 0.0,
            prev_sign: false,
            running_rms: 0.0,
            smooth_freq: 140.0,
        }
    }

    fn analyze(&mut self, samples: impl Iterator<Item = f32>) -> ChannelLraFrame {
        // Band-pass pre-filter ~35..350 Hz at 48 kHz for clean ZCR pitch tracking.
        const HP_R: f32 = 0.9954; // ~35 Hz HPF
        const LP_A: f32 = 0.044; // ~350 Hz LPF

        let mut sum_sq = 0.0f32;
        let mut peak = 0.0f32;
        let mut crossings = 0u32;
        let mut count = 0usize;

        for x in samples {
            let x = if x.is_finite() { x } else { 0.0 };
            sum_sq += x * x;
            peak = peak.max(x.abs());

            let hp = x - self.hp_prev_in + HP_R * self.hp_prev_out;
            self.hp_prev_in = x;
            self.hp_prev_out = hp;
            self.lp_state += (hp - self.lp_state) * LP_A;

            const HYST: f32 = 0.002;
            if self.lp_state >= HYST {
                if !self.prev_sign {
                    if count > 0 {
                        crossings += 1;
                    }
                    self.prev_sign = true;
                }
            } else if self.lp_state <= -HYST {
                if self.prev_sign {
                    if count > 0 {
                        crossings += 1;
                    }
                    self.prev_sign = false;
                }
            }
            count += 1;
        }

        if count == 0 {
            return ChannelLraFrame {
                amplitude: 0.0,
                freq_hz: self.smooth_freq.round() as u16,
                gain_db: None,
                transient: false,
            };
        }

        let rms = (sum_sq / count as f32).sqrt();
        let transient = peak > 0.12 && rms > self.running_rms * 2.2 + 0.04;
        // Fast attack, gentle release on running envelope for onset detection.
        let env_alpha = if rms > self.running_rms { 0.35 } else { 0.12 };
        self.running_rms += (rms - self.running_rms) * env_alpha;

        // Instantaneous dominant frequency from ZCR: f = crossings * Fs / (2 * N).
        if rms > 0.015 && crossings > 0 {
            let zcr_hz = (crossings as f32 * IN_RATE as f32) / (2.0 * count as f32);
            let clamped_hz = zcr_hz.clamp(55.0, 260.0);
            self.smooth_freq += (clamped_hz - self.smooth_freq) * 0.45;
        }

        // Blend RMS and peak, adding a crisp transient accent without clipping above 1.0.
        let base_amp = (rms * 0.85 + peak * 0.35).min(1.0);
        let shaped_amp = if transient {
            (base_amp * 1.35).min(1.0)
        } else {
            base_amp
        };

        ChannelLraFrame {
            amplitude: shaped_amp,
            freq_hz: self.smooth_freq.round().clamp(55.0, 260.0) as u16,
            gain_db: amp_to_gain_db(shaped_amp),
            transient,
        }
    }
}

/// Dual-channel 48 kHz PCM -> LRA synthesizer for BLE Triton (`0x83`) & Steam Deck (`0xEA`/`0x8F`).
pub struct LraSynthesizer {
    left: ChannelAnalyzer,
    right: ChannelAnalyzer,
}

impl LraSynthesizer {
    pub fn new() -> Self {
        Self {
            left: ChannelAnalyzer::new(),
            right: ChannelAnalyzer::new(),
        }
    }

    pub fn analyze_stereo(&mut self, frames: &[[f32; 2]]) -> (ChannelLraFrame, ChannelLraFrame) {
        let l = self.left.analyze(frames.iter().map(|f| f[0]));
        let r = self.right.analyze(frames.iter().map(|f| f[1]));
        (l, r)
    }

    /// Computes Triton grip-calibrated frequency (`freq * 1.0239`, clamped `55..=270` Hz).
    #[inline]
    pub fn grip_freq(trackpad_hz: u16) -> u16 {
        ((f32::from(trackpad_hz) * TRITON_GRIP_PITCH_RATIO).round() as u16).clamp(55, 270)
    }
}

/// Checks whether a failed `0x86` PCM arm is eligible to retry (250 ms cooldown).
pub fn should_retry_pcm_arm(now_ms: u64, last_fail_ms: Option<u64>) -> bool {
    match last_fail_ms {
        None => true,
        Some(prev) => now_ms.saturating_sub(prev) >= PCM_ARM_RETRY_GAP_MS,
    }
}

// ---------------------------------------------------------------------------
// Windows HID Transport: Shared Enumeration, 8-Slot Overlapped Write Ring,
// and Dedicated Pacing Thread
// ---------------------------------------------------------------------------

#[cfg(windows)]
mod win_hid {
    use std::collections::VecDeque;
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    use windows_sys::Win32::Devices::DeviceAndDriverInstallation::{
        DIGCF_DEVICEINTERFACE, DIGCF_PRESENT, SP_DEVICE_INTERFACE_DATA,
        SP_DEVICE_INTERFACE_DETAIL_DATA_W, SetupDiDestroyDeviceInfoList,
        SetupDiEnumDeviceInterfaces, SetupDiGetClassDevsW, SetupDiGetDeviceInterfaceDetailW,
    };
    use windows_sys::Win32::Devices::HumanInterfaceDevice::{
        HIDD_ATTRIBUTES, HIDP_CAPS, HIDP_STATUS_SUCCESS, HidD_FreePreparsedData,
        HidD_GetAttributes, HidD_GetFeature, HidD_GetHidGuid, HidD_GetPreparsedData,
        HidD_SetFeature, HidD_SetOutputReport, HidP_GetCaps,
    };
    use windows_sys::Win32::Foundation::{
        CloseHandle, ERROR_IO_PENDING, ERROR_TIMEOUT, GENERIC_READ, GENERIC_WRITE, GetLastError,
        HANDLE, INVALID_HANDLE_VALUE, WAIT_OBJECT_0,
    };
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_FLAG_OVERLAPPED, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
        WriteFile,
    };
    use windows_sys::Win32::System::IO::{CancelIoEx, GetOverlappedResult, OVERLAPPED};
    use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    use super::*;

    const WRITE_RING_SLOTS: usize = 8;

    struct HidDevice {
        handle: HANDLE,
        kind: SteamDeviceKind,
        vid: u16,
        pid: u16,
        output_len: usize,
        feature_len: usize,
        puck_slot: Option<u8>,
        puck_connected: Option<bool>,
    }

    impl Drop for HidDevice {
        fn drop(&mut self) {
            if !self.handle.is_null() && self.handle != INVALID_HANDLE_VALUE {
                // SAFETY: valid handle owned by `HidDevice`.
                unsafe {
                    CancelIoEx(self.handle, std::ptr::null());
                    CloseHandle(self.handle);
                }
            }
        }
    }

    /// 8-slot overlapped `WriteFile` ring for jitter-free USB/Puck 8 kHz PCM streaming
    /// (533 pkt/s s16 or 258 pkt/s mu-law without synchronous write stalling).
    struct OverlappedWriteRing {
        slots: Vec<WriteSlot>,
        next: usize,
        hard_failures: u64,
        last_err_log: Option<Instant>,
    }

    struct WriteSlot {
        buf: Box<[u8]>,
        overlapped: Box<OVERLAPPED>,
        event: HANDLE,
        in_flight: bool,
    }

    impl OverlappedWriteRing {
        fn new(report_len: usize) -> Option<Self> {
            let mut slots: Vec<WriteSlot> = Vec::with_capacity(WRITE_RING_SLOTS);
            for _ in 0..WRITE_RING_SLOTS {
                // SAFETY: manual-reset, initially unsignaled anonymous event.
                let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
                if event.is_null() {
                    for s in slots {
                        unsafe { CloseHandle(s.event) };
                    }
                    return None;
                }
                let mut ov = Box::new(OVERLAPPED::default());
                ov.hEvent = event;
                slots.push(WriteSlot {
                    buf: vec![0u8; report_len].into_boxed_slice(),
                    overlapped: ov,
                    event,
                    in_flight: false,
                });
            }
            Some(Self {
                slots,
                next: 0,
                hard_failures: 0,
                last_err_log: None,
            })
        }

        fn harvest(&mut self, handle: HANDLE) {
            for slot in &mut self.slots {
                if !slot.in_flight {
                    continue;
                }
                // SAFETY: valid event handle.
                let signaled = unsafe { WaitForSingleObject(slot.event, 0) } == WAIT_OBJECT_0;
                if signaled {
                    let mut transferred = 0u32;
                    // SAFETY: completed overlapped I/O.
                    let ok = unsafe {
                        GetOverlappedResult(handle, &*slot.overlapped, &mut transferred, 0)
                    };
                    if ok == 0 {
                        let err = unsafe { GetLastError() };
                        self.hard_failures += 1;
                        let now = Instant::now();
                        if self
                            .last_err_log
                            .is_none_or(|t| now.duration_since(t) >= Duration::from_secs(5))
                        {
                            self.last_err_log = Some(now);
                            tracing::warn!(
                                win32_err = err,
                                hard_failures = self.hard_failures,
                                "steam_haptics: async WriteFile completion failed"
                            );
                        }
                    }
                    slot.in_flight = false;
                }
            }
        }

        /// Submits `payload` asynchronously. Returns `Ok(true)` if queued/completed,
        /// `Ok(false)` if all 8 slots are currently busy, `Err(win32_err)` on fatal handle error.
        fn try_submit(&mut self, handle: HANDLE, payload: &[u8]) -> Result<bool, u32> {
            self.harvest(handle);
            let idx = (0..self.slots.len())
                .map(|off| (self.next + off) % self.slots.len())
                .find(|&i| !self.slots[i].in_flight);
            let Some(i) = idx else {
                return Ok(false);
            };
            self.next = (i + 1) % self.slots.len();
            let slot = &mut self.slots[i];
            slot.buf.fill(0);
            let copy_n = payload.len().min(slot.buf.len());
            slot.buf[..copy_n].copy_from_slice(&payload[..copy_n]);
            *slot.overlapped = OVERLAPPED::default();
            slot.overlapped.hEvent = slot.event;

            let mut written = 0u32;
            // SAFETY: `slot.buf` and `slot.overlapped` are heap-pinned (`Box`) until harvested.
            let ok = unsafe {
                WriteFile(
                    handle,
                    slot.buf.as_ptr(),
                    slot.buf.len() as u32,
                    &mut written,
                    &mut *slot.overlapped,
                )
            };
            if ok != 0 {
                slot.in_flight = false;
                Ok(true)
            } else {
                let err = unsafe { GetLastError() };
                if err == ERROR_IO_PENDING {
                    slot.in_flight = true;
                    Ok(true)
                } else {
                    self.hard_failures += 1;
                    Err(err)
                }
            }
        }

        fn drain_and_close(mut self, handle: HANDLE) {
            // SAFETY: cancel pending writes before dropping heap buffers so kernel never touches freed memory.
            unsafe {
                CancelIoEx(handle, std::ptr::null());
            }
            for slot in &mut self.slots {
                if slot.in_flight {
                    let mut transferred = 0u32;
                    let _ = unsafe {
                        WaitForSingleObject(slot.event, 50);
                        GetOverlappedResult(handle, &*slot.overlapped, &mut transferred, 0)
                    };
                    slot.in_flight = false;
                }
                unsafe { CloseHandle(slot.event) };
            }
        }
    }

    fn write_sync_overlapped(handle: HANDLE, payload: &[u8], report_len: usize) -> Result<(), u32> {
        let mut buf = vec![0u8; report_len.max(payload.len())];
        buf[..payload.len()].copy_from_slice(payload);
        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        if event.is_null() {
            return Err(unsafe { GetLastError() });
        }
        let mut ov = OVERLAPPED::default();
        ov.hEvent = event;
        let mut written = 0u32;
        let ok = unsafe { WriteFile(handle, buf.as_ptr(), buf.len() as u32, &mut written, &mut ov) };
        let result = if ok != 0 {
            Ok(())
        } else {
            let err = unsafe { GetLastError() };
            if err == ERROR_IO_PENDING {
                let waited = unsafe { WaitForSingleObject(event, 100) };
                if waited == WAIT_OBJECT_0 {
                    if unsafe { GetOverlappedResult(handle, &ov, &mut written, 0) != 0 } {
                        Ok(())
                    } else {
                        Err(unsafe { GetLastError() })
                    }
                } else {
                    unsafe { CancelIoEx(handle, &ov) };
                    Err(ERROR_TIMEOUT)
                }
            } else {
                Err(err)
            }
        };
        unsafe { CloseHandle(event) };
        result
    }

    fn send_output_report_checked(dev: &HidDevice, payload: &[u8]) -> Result<(), u32> {
        let len = dev.output_len.max(payload.len());
        match dev.kind {
            // Wired/dongle Triton firmware rejects SET_REPORT (error 31); use interrupt pipe WriteFile.
            SteamDeviceKind::TritonUsb
            | SteamDeviceKind::TritonPuck
            | SteamDeviceKind::CustomTriton => write_sync_overlapped(dev.handle, payload, len),
            // BLE Triton uses HidD_SetOutputReport.
            SteamDeviceKind::TritonBle => {
                let mut buf = vec![0u8; len];
                buf[..payload.len()].copy_from_slice(payload);
                if unsafe { HidD_SetOutputReport(dev.handle, buf.as_ptr().cast(), buf.len() as u32) }
                {
                    Ok(())
                } else {
                    Err(unsafe { GetLastError() })
                }
            }
            SteamDeviceKind::SteamDeck => Err(0),
        }
    }

    fn send_output_report(dev: &HidDevice, payload: &[u8]) -> bool {
        send_output_report_checked(dev, payload).is_ok()
    }

    fn send_feature_report(dev: &HidDevice, payload: &[u8; 65]) -> bool {
        let len = dev.feature_len.max(65);
        let mut buf = vec![0u8; len];
        buf[..65].copy_from_slice(payload);
        unsafe { HidD_SetFeature(dev.handle, buf.as_ptr().cast(), buf.len() as u32) }
    }

    /// Parses optional `LARP_STEAM_HID_SLOT=0..3` for Proteus/Nereid 4-slot dongles (`mi_02..mi_05`).
    fn query_puck_wireless_state(handle: HANDLE, feature_len: usize) -> Option<bool> {
        let len = feature_len.max(65);
        let req = encode_puck_wireless_state_query(len);
        // SAFETY: `req` is a valid Feature Report 0x01 buffer of length `len`.
        if !unsafe { HidD_SetFeature(handle, req.as_ptr().cast(), req.len() as u32) } {
            return None;
        }
        let mut resp = vec![0u8; len];
        resp[0] = 0x01;
        // SAFETY: `resp` is a valid writable Feature Report 0x01 buffer of length `len`.
        if !unsafe { HidD_GetFeature(handle, resp.as_mut_ptr().cast(), resp.len() as u32) } {
            return None;
        }
        parse_puck_wireless_state(&resp)
    }

    fn requested_puck_slot() -> Option<u8> {
        std::env::var("LARP_STEAM_HID_SLOT")
            .ok()
            .and_then(|s| s.trim().parse::<u8>().ok())
            .filter(|&n| n <= 3)
    }

    /// Scans Windows HID interfaces for a Valve Steam Controller / Steam Deck vendor
    /// collection (`UsagePage == 0xFF00`) opened with `FILE_SHARE_READ | FILE_SHARE_WRITE`
    /// so Steam Input retains full exclusive-free access.
    fn open_steam_controller(override_id: Option<HidPidOverride>) -> Option<HidDevice> {
        let mut guid = windows_sys::core::GUID::from_u128(0);
        unsafe { HidD_GetHidGuid(&mut guid) };
        let set = unsafe {
            SetupDiGetClassDevsW(
                &guid,
                std::ptr::null(),
                std::ptr::null_mut(),
                DIGCF_PRESENT | DIGCF_DEVICEINTERFACE,
            )
        };
        if set == INVALID_HANDLE_VALUE as isize {
            return None;
        }
        let puck_slot = requested_puck_slot();
        let mut best: Option<(u8, HidDevice)> = None;
        let mut index = 0u32;
        loop {
            let mut iface = SP_DEVICE_INTERFACE_DATA {
                cbSize: size_of::<SP_DEVICE_INTERFACE_DATA>() as u32,
                ..Default::default()
            };
            let ok = unsafe {
                SetupDiEnumDeviceInterfaces(set, std::ptr::null(), &guid, index, &mut iface)
            };
            if ok == 0 {
                break;
            }
            index += 1;

            let mut required = 0u32;
            unsafe {
                SetupDiGetDeviceInterfaceDetailW(
                    set,
                    &iface,
                    std::ptr::null_mut(),
                    0,
                    &mut required,
                    std::ptr::null_mut(),
                );
            }
            if required == 0 || required > 4096 {
                continue;
            }
            let mut detail_buf = vec![0u8; required as usize];
            let detail = detail_buf.as_mut_ptr().cast::<SP_DEVICE_INTERFACE_DETAIL_DATA_W>();
            unsafe {
                (*detail).cbSize = size_of::<SP_DEVICE_INTERFACE_DETAIL_DATA_W>() as u32;
            }
            let ok = unsafe {
                SetupDiGetDeviceInterfaceDetailW(
                    set,
                    &iface,
                    detail,
                    required,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            };
            if ok == 0 {
                continue;
            }
            let path_ptr = unsafe { std::ptr::addr_of!((*detail).DevicePath).cast::<u16>() };
            let mut path_len = 0usize;
            while unsafe { *path_ptr.add(path_len) } != 0 {
                path_len += 1;
            }
            let path_slice = unsafe { std::slice::from_raw_parts(path_ptr, path_len) };
            let path_lower = String::from_utf16_lossy(path_slice).to_ascii_lowercase();

            // Shared open (never exclusive) so Steam Input keeps reading seamlessly.
            let handle = unsafe {
                CreateFileW(
                    path_ptr,
                    GENERIC_READ | GENERIC_WRITE,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    std::ptr::null(),
                    OPEN_EXISTING,
                    FILE_FLAG_OVERLAPPED,
                    std::ptr::null_mut(),
                )
            };
            if handle == INVALID_HANDLE_VALUE {
                continue;
            }

            let mut attrs = HIDD_ATTRIBUTES {
                Size: size_of::<HIDD_ATTRIBUTES>() as u32,
                ..Default::default()
            };
            if !unsafe { HidD_GetAttributes(handle, &mut attrs) } {
                unsafe { CloseHandle(handle) };
                continue;
            }
            let Some(kind) = classify_device(attrs.VendorID, attrs.ProductID, override_id) else {
                unsafe { CloseHandle(handle) };
                continue;
            };

            let mut preparsed = 0isize;
            if !unsafe { HidD_GetPreparsedData(handle, &mut preparsed) } {
                unsafe { CloseHandle(handle) };
                continue;
            }
            let mut caps = HIDP_CAPS::default();
            let status = unsafe { HidP_GetCaps(preparsed, &mut caps) };
            unsafe { HidD_FreePreparsedData(preparsed) };
            if status != HIDP_STATUS_SUCCESS || caps.UsagePage != VALVE_VENDOR_USAGE_PAGE {
                unsafe { CloseHandle(handle) };
                continue;
            }

            let feature_len = usize::from(caps.FeatureReportByteLength).max(65);

            // For Proteus/Nereid 4-slot dongles, honor `mi_02..mi_05` (SDL_hidapi_steam_triton.c:458)
            // and query `0xB4` (`DONGLE_GET_WIRELESS_STATE`) so we attach to the connected slot
            // instead of blindly opening an empty `mi_02`.
            let (slot, puck_connected) = if kind == SteamDeviceKind::TritonPuck {
                let Some(slot) = parse_puck_slot_from_path(&path_lower) else {
                    unsafe { CloseHandle(handle) };
                    continue;
                };
                if let Some(want) = puck_slot {
                    if slot != want {
                        unsafe { CloseHandle(handle) };
                        continue;
                    }
                }
                let connected = query_puck_wireless_state(handle, feature_len);
                if puck_slot.is_none() && connected == Some(false) {
                    unsafe { CloseHandle(handle) };
                    continue;
                }
                (Some(slot), connected)
            } else {
                (None, None)
            };

            // Priority: wired Triton > connected Puck slot > unknown-state Puck (mi_02 preferred)
            // > CustomTriton > BLE Triton > Steam Deck.
            let priority = match kind {
                SteamDeviceKind::TritonUsb => 0,
                SteamDeviceKind::TritonPuck => match (puck_connected, slot) {
                    (Some(true), Some(0)) => 1,
                    (Some(true), _) => 2,
                    (_, Some(0)) => 3,
                    _ => 4,
                },
                SteamDeviceKind::CustomTriton => 5,
                SteamDeviceKind::TritonBle => 6,
                SteamDeviceKind::SteamDeck => 7,
            };

            let dev = HidDevice {
                handle,
                kind,
                vid: attrs.VendorID,
                pid: attrs.ProductID,
                output_len: usize::from(caps.OutputReportByteLength).max(64),
                feature_len,
                puck_slot: slot,
                puck_connected,
            };
            if best.as_ref().is_none_or(|(p, _)| priority < *p) {
                best = Some((priority, dev));
            }
        }
        unsafe { SetupDiDestroyDeviceInfoList(set) };
        best.map(|(_, d)| d)
    }

    fn arm_triton_pcm(dev: &HidDevice, targets: &[u8], mode_byte: u8) -> Result<(), (u8, u8, u32)> {
        // TritonLib / PadForge idempotent arm order: disable all targets, sleep 10 ms, enable all.
        for &t in targets {
            let pkt = encode_triton_pcm_config(TRITON_PCM_OP_DISABLE, t, 0, dev.output_len);
            if let Err(err) = send_output_report_checked(dev, &pkt) {
                return Err((TRITON_PCM_OP_DISABLE, t, err));
            }
        }
        std::thread::sleep(Duration::from_millis(10));
        for &t in targets {
            let pkt = encode_triton_pcm_config(TRITON_PCM_OP_ENABLE, t, mode_byte, dev.output_len);
            if let Err(err) = send_output_report_checked(dev, &pkt) {
                return Err((TRITON_PCM_OP_ENABLE, t, err));
            }
        }
        Ok(())
    }

    fn disarm_triton_pcm(dev: &HidDevice, targets: &[u8]) {
        for &t in targets {
            let pkt = encode_triton_pcm_config(TRITON_PCM_OP_DISABLE, t, 0, dev.output_len);
            let _ = send_output_report(dev, &pkt);
        }
    }

    pub fn run(mode: SteamHapticsMode) {
        let override_id = parse_hid_pid(std::env::var("LARP_STEAM_HID_PID").ok().as_deref());
        let lpf_hz = parse_lpf_hz(std::env::var("LARP_STEAM_HAPTICS_LPF_HZ").ok().as_deref());
        let target_mask =
            parse_target_mask(std::env::var("LARP_STEAM_HAPTICS_TARGET").ok().as_deref());
        let tone_rate_hz =
            parse_tone_rate_hz(std::env::var("LARP_STEAM_HAPTICS_RATE_HZ").ok().as_deref());
        let rumble_mix = super::super::haptics::rumble_mix();
        let mut announced_wait = false;

        while !STOPPING.load(Ordering::Acquire) {
            let Some(dev) = open_steam_controller(override_id) else {
                STREAMING.store(false, Ordering::Release);
                if !announced_wait {
                    tracing::info!(
                        ?override_id,
                        "steam_haptics: waiting for Steam Controller / Steam Deck vendor HID (VID 0x28DE)"
                    );
                    announced_wait = true;
                }
                std::thread::sleep(Duration::from_millis(1000));
                continue;
            };
            announced_wait = false;

            let mut lane = select_lane(dev.kind, mode);
            let gain_db = 20.0 * f32::from_bits(GAIN_BITS.load(Ordering::Relaxed)).log10();
            tracing::info!(
                vid = format_args!("{:#06x}", dev.vid),
                pid = format_args!("{:#06x}", dev.pid),
                kind = ?dev.kind,
                ?lane,
                output_len = dev.output_len,
                puck_slot = ?dev.puck_slot,
                puck_connected = ?dev.puck_connected,
                lpf_hz,
                gain_db = format_args!("{gain_db:.1}"),
                rumble_mix = format_args!("{rumble_mix:.2}"),
                "steam_haptics: connected"
            );

            STREAMING.store(true, Ordering::Release);
            let disconnected = if lane.is_pcm() {
                match OverlappedWriteRing::new(dev.output_len) {
                    Some(ring) => run_pcm_session(&dev, lane, target_mask, lpf_hz, rumble_mix, ring),
                    None => {
                        tracing::warn!(
                            "steam_haptics: overlapped write ring init failed; falling back to 0x83 tone lane"
                        );
                        lane = ActiveLane::TritonLfoTone;
                        run_tone_session(&dev, lane, tone_rate_hz, rumble_mix)
                    }
                }
            } else {
                run_tone_session(&dev, lane, tone_rate_hz, rumble_mix)
            };
            STREAMING.store(false, Ordering::Release);

            if disconnected && !STOPPING.load(Ordering::Acquire) {
                tracing::info!("steam_haptics: device disconnected; waiting to reconnect");
                std::thread::sleep(Duration::from_millis(500));
            }
        }
    }

    /// Runs the 100 Hz (10 ms tick = 480 frames @ 48 kHz = 80 frames @ 8 kHz) native
    /// `0x86` / `0x88` PCM session with 2 s idle hangover, 250 ms retry gate, and
    /// 8-slot overlapped writes.
    fn run_pcm_session(
        dev: &HidDevice,
        lane: ActiveLane,
        target_mask: PcmTargetMask,
        lpf_hz: f32,
        rumble_mix: f32,
        mut write_ring: OverlappedWriteRing,
    ) -> bool {
        let targets = target_mask.targets();
        let mode_byte = lane.pcm_mode_byte().unwrap_or(TRITON_PCM_MODE_8K_MULAW);
        let frames_per_pkt = lane.pcm_frames_per_packet();
        let mut fusion = SteamRumbleFusion::new();
        let mut downsampler = TritonPcmDownsampler::new(lpf_hz);
        let mut pending: VecDeque<[i16; 2]> = VecDeque::with_capacity(PCM_PENDING_CAP_FRAMES);
        let mut armed = false;
        let mut logged_arm_ok = false;
        let mut logged_first_pkt = false;
        let mut consecutive_arm_fails = 0u32;
        let mut last_arm_err_log: Option<Instant> = None;
        let mut last_content: Option<Instant> = None;
        let mut last_arm_fail: Option<u64> = None;
        let started = Instant::now();
        let mut raw_48k = [[0.0f32; 2]; 480];
        let mut next_tick = Instant::now();
        let mut disconnected = false;

        while !STOPPING.load(Ordering::Acquire) {
            next_tick += Duration::from_millis(10);
            let now = Instant::now();
            if next_tick > now {
                std::thread::sleep(next_tick - now);
            } else if now.duration_since(next_tick) > Duration::from_millis(40) {
                // Re-baseline pacing grid after stall.
                next_tick = now;
            }

            let gain = f32::from_bits(GAIN_BITS.load(Ordering::Relaxed));
            let (low, high, lt, rt) = load_rumble_4();
            let got = {
                let mut guard = STEAM_RING.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(ring) = guard.as_mut() {
                    ring.trim(RING_BACKLOG);
                    ring.pop_into(&mut raw_48k)
                } else {
                    0
                }
            };
            for f in &mut raw_48k[got..] {
                *f = [0.0, 0.0];
            }

            let check_first_pad = got > 0 && !LOGGED_FIRST_PAD_HAPTICS.load(Ordering::Relaxed);
            let mut raw_peak = 0.0f32;
            let mut raw_sq = 0.0f32;
            let mut post_lpf_sq = 0.0f32;

            // Band-limit PadHaptics before rumble fusion so out-of-band >LPF energy
            // neither ducks SetRumbleState nor trips soft_limit before being filtered out.
            for (idx, f) in raw_48k.iter_mut().enumerate() {
                if check_first_pad && idx < got {
                    let l0 = if f[0].is_finite() { f[0] } else { 0.0 };
                    let r0 = if f[1].is_finite() { f[1] } else { 0.0 };
                    raw_peak = raw_peak.max(l0.abs()).max(r0.abs());
                    raw_sq += l0 * l0 + r0 * r0;
                }
                let lp = downsampler.filter_sample([f[0] * gain, f[1] * gain]);
                if check_first_pad && idx < got {
                    post_lpf_sq += lp[0] * lp[0] + lp[1] * lp[1];
                }
                *f = fusion.process_sample(lp[0], lp[1], low, high, lt, rt, rumble_mix);
            }

            if check_first_pad
                && raw_peak >= 1e-4
                && !LOGGED_FIRST_PAD_HAPTICS.swap(true, Ordering::Relaxed)
            {
                let denom = (got * 2) as f32;
                let raw_rms = (raw_sq / denom).sqrt();
                let post_lpf_rms = (post_lpf_sq / denom).sqrt();
                let gain_db = 20.0 * gain.log10();
                tracing::info!(
                    frames = got,
                    raw_peak = format_args!("{raw_peak:.4}"),
                    raw_rms = format_args!("{raw_rms:.4}"),
                    post_lpf_rms = format_args!("{post_lpf_rms:.4}"),
                    gain_db = format_args!("{gain_db:.1}"),
                    "steam_haptics: first non-zero PadHaptics block"
                );
            }

            let (_, audible) = downsampler.decimate_block(&raw_48k, &mut pending);
            let now = Instant::now();
            if audible {
                last_content = Some(now);
            }
            let wanted = last_content
                .is_some_and(|t| now.duration_since(t) < Duration::from_millis(PCM_HANGOVER_MS));

            if wanted && !armed {
                let now_ms = started.elapsed().as_millis() as u64;
                if should_retry_pcm_arm(now_ms, last_arm_fail) {
                    match arm_triton_pcm(dev, targets, mode_byte) {
                        Ok(()) => {
                            armed = true;
                            last_arm_fail = None;
                            consecutive_arm_fails = 0;
                            pending.clear();
                            if !logged_arm_ok {
                                logged_arm_ok = true;
                                tracing::info!(
                                    ?targets,
                                    mode_byte,
                                    output_len = dev.output_len,
                                    "steam_haptics: 0x86 PCM stream armed"
                                );
                            }
                        }
                        Err((op, target, win32_err)) => {
                            last_arm_fail = Some(now_ms);
                            consecutive_arm_fails = consecutive_arm_fails.saturating_add(1);
                            if last_arm_err_log
                                .is_none_or(|t| now.duration_since(t) >= Duration::from_secs(5))
                            {
                                last_arm_err_log = Some(now);
                                tracing::warn!(
                                    op,
                                    target,
                                    mode_byte,
                                    win32_err,
                                    consecutive_arm_fails,
                                    "steam_haptics: 0x86 PCM arm failed"
                                );
                            }
                            if consecutive_arm_fails >= PCM_MAX_CONSECUTIVE_ARM_FAILS {
                                tracing::warn!(
                                    consecutive_arm_fails,
                                    win32_err,
                                    "steam_haptics: 0x86 arm failed repeatedly; releasing session to re-enumerate"
                                );
                                disconnected = true;
                                break;
                            }
                        }
                    }
                }
            } else if !wanted && armed {
                disarm_triton_pcm(dev, targets);
                armed = false;
                pending.clear();
                downsampler.reset();
            }

            if !armed {
                pending.clear();
                continue;
            }

            // Pack and submit whole 0x88 packets (up to 6/tick for s16, 3/tick for mu-law).
            let mut pkt_frames = [[0i16; 2]; PCM_MULAW_FRAMES_PER_PACKET];
            while pending.len() >= frames_per_pkt {
                for slot in &mut pkt_frames[..frames_per_pkt] {
                    *slot = pending.pop_front().unwrap_or([0, 0]);
                }
                let packet = match lane {
                    ActiveLane::TritonPcmS16 => {
                        encode_triton_pcm_s16_packet(&pkt_frames[..frames_per_pkt])
                    }
                    _ => encode_triton_pcm_mulaw_packet(&pkt_frames[..frames_per_pkt]),
                };
                match write_ring.try_submit(dev.handle, &packet) {
                    Ok(true) => {
                        if !logged_first_pkt {
                            logged_first_pkt = true;
                            tracing::info!(
                                ?lane,
                                frames_per_pkt,
                                "steam_haptics: first 0x88 PCM packet submitted"
                            );
                        }
                    }
                    Ok(false) => {
                        // All 8 slots busy; keep remaining frames for next tick.
                        for &f in pkt_frames[..frames_per_pkt].iter().rev() {
                            if pending.len() < PCM_PENDING_CAP_FRAMES {
                                pending.push_front(f);
                            }
                        }
                        break;
                    }
                    Err(win32_err) => {
                        tracing::warn!(
                            win32_err,
                            hard_failures = write_ring.hard_failures,
                            "steam_haptics: 0x88 WriteFile failed; dropping session"
                        );
                        disconnected = true;
                        break;
                    }
                }
            }
            if disconnected {
                break;
            }
        }

        if armed {
            disarm_triton_pcm(dev, targets);
        }
        write_ring.drain_and_close(dev.handle);
        disconnected
    }

    /// Runs the high-rate `0x83` (Triton BLE / forced tone) or `0xEA`/`0x8F` (Steam Deck)
    /// LRA synthesizer session.
    fn run_tone_session(
        dev: &HidDevice,
        lane: ActiveLane,
        tone_rate_hz: u32,
        rumble_mix: f32,
    ) -> bool {
        let min_ms = if dev.kind == SteamDeviceKind::TritonBle {
            BLE_MIN_INTERVAL_MS
        } else {
            (1000 / tone_rate_hz.max(25)).max(4) as u64
        };
        let tick = Duration::from_millis(min_ms);
        let block_frames = ((IN_RATE as u64 * min_ms) / 1000).clamp(192, 1920) as usize;
        let duration_ms = ((min_ms + 20).min(120)) as u16;

        let mut fusion = SteamRumbleFusion::new();
        let mut synth = LraSynthesizer::new();
        let mut raw_48k = vec![[0.0f32; 2]; block_frames];
        let mut was_active = false;
        let mut disconnected = false;
        let mut next_tick = Instant::now();

        while !STOPPING.load(Ordering::Acquire) {
            next_tick += tick;
            let now = Instant::now();
            if next_tick > now {
                std::thread::sleep(next_tick - now);
            } else if now.duration_since(next_tick) > Duration::from_millis(80) {
                next_tick = now;
            }

            let gain = f32::from_bits(GAIN_BITS.load(Ordering::Relaxed));
            let (low, high, lt, rt) = load_rumble_4();
            let got = {
                let mut guard = STEAM_RING.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(ring) = guard.as_mut() {
                    ring.trim(RING_BACKLOG);
                    ring.pop_into(&mut raw_48k)
                } else {
                    0
                }
            };
            for f in &mut raw_48k[got..] {
                *f = [0.0, 0.0];
            }
            for f in &mut raw_48k {
                *f = fusion.process_sample(f[0] * gain, f[1] * gain, low, high, lt, rt, rumble_mix);
            }

            let (left, right) = synth.analyze_stereo(&raw_48k);
            let active_now = left.gain_db.is_some() || right.gain_db.is_some();

            if !active_now {
                if was_active {
                    let ok = stop_tone_actuators(dev, lane);
                    was_active = false;
                    if !ok {
                        disconnected = true;
                        break;
                    }
                }
                continue;
            }

            let ok = match lane {
                ActiveLane::TritonLfoTone => {
                    // Over BLE, lead the first arm of a cue with a zero 0x80 clear.
                    if !was_active && dev.kind == SteamDeviceKind::TritonBle {
                        let clr = encode_triton_rumble_clear(dev.output_len);
                        let _ = send_output_report(dev, &clr);
                    }
                    let mut all_ok = true;
                    // Wired/puck 0x83 firmware limit: drive {0, 3}; BLE drives all 4 {0, 1, 3, 4}.
                    let actuators: &[(u8, ChannelLraFrame, bool)] =
                        if dev.kind == SteamDeviceKind::TritonBle {
                            &[
                                (TRITON_ACTUATOR_LEFT_TRACKPAD, left, false),
                                (TRITON_ACTUATOR_RIGHT_TRACKPAD, right, false),
                                (TRITON_ACTUATOR_LEFT_GRIP, left, true),
                                (TRITON_ACTUATOR_RIGHT_GRIP, right, true),
                            ]
                        } else {
                            &[
                                (TRITON_ACTUATOR_LEFT_TRACKPAD, left, false),
                                (TRITON_ACTUATOR_LEFT_GRIP, right, true),
                            ]
                        };
                    for &(id, ch, is_grip) in actuators {
                        let pkt = if let Some(db) = ch.gain_db {
                            let hz = if is_grip {
                                LraSynthesizer::grip_freq(ch.freq_hz)
                            } else {
                                ch.freq_hz
                            };
                            encode_triton_lfo_tone(id, db, hz, duration_ms, 0, 0, dev.output_len)
                        } else {
                            encode_triton_lfo_stop(id, dev.output_len)
                        };
                        if !send_output_report(dev, &pkt) {
                            all_ok = false;
                            break;
                        }
                    }
                    all_ok
                }
                ActiveLane::DeckHapticCmd => {
                    let l_pkt = if let Some(db) = left.gain_db {
                        encode_deck_haptic_cmd(1, 3, db, left.freq_hz, duration_ms as i16, 0, 0)
                    } else {
                        encode_deck_haptic_cmd(1, 0, -40, 0, 0, 0, 0)
                    };
                    let r_pkt = if let Some(db) = right.gain_db {
                        encode_deck_haptic_cmd(2, 3, db, right.freq_hz, duration_ms as i16, 0, 0)
                    } else {
                        encode_deck_haptic_cmd(2, 0, -40, 0, 0, 0, 0)
                    };
                    send_feature_report(dev, &l_pkt) && send_feature_report(dev, &r_pkt)
                }
                ActiveLane::DeckHapticPulse => {
                    let mut all_ok = true;
                    for (which_pad, ch) in [(1u8, left), (0u8, right)] {
                        if ch.gain_db.is_some() {
                            let period_us = (1_000_000 / u32::from(ch.freq_hz.max(55))) as u16;
                            let duty = ((f32::from(period_us) * (0.15 + 0.35 * ch.amplitude)) as u16)
                                .clamp(200, period_us / 2);
                            let off = period_us.saturating_sub(duty).max(200);
                            let repeats = ((min_ms * 1000) / u64::from(period_us.max(1))).clamp(1, 12) as u16;
                            let pkt = encode_haptic_pulse_feature(which_pad, duty, off, repeats);
                            if !send_feature_report(dev, &pkt) {
                                all_ok = false;
                                break;
                            }
                        }
                    }
                    all_ok
                }
                _ => false,
            };

            was_active = true;
            if !ok {
                disconnected = true;
                break;
            }
        }

        if was_active {
            let _ = stop_tone_actuators(dev, lane);
        }
        disconnected
    }

    fn stop_tone_actuators(dev: &HidDevice, lane: ActiveLane) -> bool {
        match lane {
            ActiveLane::TritonLfoTone => {
                let ids: &[u8] = if dev.kind == SteamDeviceKind::TritonBle {
                    &[
                        TRITON_ACTUATOR_LEFT_TRACKPAD,
                        TRITON_ACTUATOR_RIGHT_TRACKPAD,
                        TRITON_ACTUATOR_LEFT_GRIP,
                        TRITON_ACTUATOR_RIGHT_GRIP,
                    ]
                } else {
                    &[TRITON_ACTUATOR_LEFT_TRACKPAD, TRITON_ACTUATOR_LEFT_GRIP]
                };
                ids.iter()
                    .all(|&id| send_output_report(dev, &encode_triton_lfo_stop(id, dev.output_len)))
            }
            ActiveLane::DeckHapticCmd => {
                let off = encode_deck_haptic_cmd(3, 0, -40, 0, 0, 0, 0);
                send_feature_report(dev, &off)
            }
            ActiveLane::DeckHapticPulse => true,
            _ => true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_parsers_handle_defaults_and_overrides() {
        assert_eq!(parse_mode(None), SteamHapticsMode::Off);
        assert_eq!(parse_mode(Some("0")), SteamHapticsMode::Off);
        assert_eq!(parse_mode(Some("1")), SteamHapticsMode::Auto);
        assert_eq!(parse_mode(Some("pcm ")), SteamHapticsMode::ForcePcm);
        assert_eq!(parse_mode(Some("tone")), SteamHapticsMode::ForceTone);
        assert_eq!(parse_mode(Some("pulse")), SteamHapticsMode::ForcePulse);

        assert_eq!(
            parse_hid_pid(Some("0x1304")),
            Some(HidPidOverride {
                vid: VALVE_VID,
                pid: 0x1304
            })
        );
        assert_eq!(
            parse_hid_pid(Some("1302")),
            Some(HidPidOverride {
                vid: VALVE_VID,
                pid: 0x1302
            })
        );
        assert_eq!(
            parse_hid_pid(Some("28DE:1309")),
            Some(HidPidOverride {
                vid: 0x28DE,
                pid: 0x1309
            })
        );
        assert_eq!(parse_hid_pid(Some("not-hex")), None);

        assert_eq!(parse_lpf_hz(None), DEFAULT_LPF_HZ);
        assert_eq!(parse_lpf_hz(Some("400")), 400.0);
        assert_eq!(parse_lpf_hz(Some("10")), 80.0);
        assert_eq!(parse_lpf_hz(Some("9999")), 1500.0);

        assert_eq!(parse_target_mask(None), PcmTargetMask::Both);
        assert_eq!(parse_target_mask(Some("grips")), PcmTargetMask::GripsOnly);
        assert_eq!(parse_target_mask(Some("trackpads")), PcmTargetMask::TrackpadsOnly);

        assert_eq!(parse_tone_rate_hz(None), 125);
        assert_eq!(parse_tone_rate_hz(Some("250")), 250);
        assert_eq!(parse_tone_rate_hz(Some("5")), 25);
        assert_eq!(parse_tone_rate_hz(Some("999")), 250);
    }

    #[test]
    fn device_classification_and_lane_selection_match_hardware_specs() {
        assert_eq!(
            classify_device(VALVE_VID, PID_TRITON_USB, None),
            Some(SteamDeviceKind::TritonUsb)
        );
        assert_eq!(
            classify_device(VALVE_VID, PID_TRITON_PROTEUS, None),
            Some(SteamDeviceKind::TritonPuck)
        );
        assert_eq!(
            classify_device(VALVE_VID, PID_TRITON_NEREID, None),
            Some(SteamDeviceKind::TritonPuck)
        );
        assert_eq!(
            classify_device(VALVE_VID, PID_TRITON_BLE, None),
            Some(SteamDeviceKind::TritonBle)
        );
        assert_eq!(
            classify_device(VALVE_VID, PID_STEAM_DECK, None),
            Some(SteamDeviceKind::SteamDeck)
        );
        assert_eq!(classify_device(0x054C, 0x0CE6, None), None);

        // Custom future PID via LARP_STEAM_HID_PID
        let custom = parse_hid_pid(Some("0x1399"));
        assert_eq!(
            classify_device(VALVE_VID, 0x1399, custom),
            Some(SteamDeviceKind::CustomTriton)
        );
        assert_eq!(classify_device(VALVE_VID, PID_TRITON_USB, custom), None);

        assert_eq!(
            select_lane(SteamDeviceKind::TritonUsb, SteamHapticsMode::Auto),
            ActiveLane::TritonPcmS16
        );
        assert_eq!(
            select_lane(SteamDeviceKind::TritonPuck, SteamHapticsMode::Auto),
            ActiveLane::TritonPcmMuLaw
        );
        assert_eq!(
            select_lane(SteamDeviceKind::TritonBle, SteamHapticsMode::Auto),
            ActiveLane::TritonLfoTone
        );
        assert_eq!(
            select_lane(SteamDeviceKind::SteamDeck, SteamHapticsMode::Auto),
            ActiveLane::DeckHapticCmd
        );
        assert_eq!(
            select_lane(SteamDeviceKind::SteamDeck, SteamHapticsMode::ForcePulse),
            ActiveLane::DeckHapticPulse
        );
        assert_eq!(
            select_lane(SteamDeviceKind::CustomTriton, SteamHapticsMode::Auto),
            ActiveLane::TritonPcmMuLaw
        );
    }

    #[test]
    fn mulaw_golden_vectors_and_s16_edge_cases() {
        assert_eq!(encode_mulaw(0), 0xFF, "0 must encode to G.711 silence 0xFF");
        assert_eq!(encode_mulaw(32767), 0x80, "+full scale -> 0x80");
        assert_eq!(encode_mulaw(-32767), 0x00, "-full scale -> 0x00");
        assert_eq!(
            encode_mulaw(i16::MIN),
            0x00,
            "-32768 must clamp safely without negation overflow"
        );
        // Polarity bit (MSB is inverted: 1 for positive, 0 for negative).
        assert_ne!(encode_mulaw(4000) & 0x80, 0);
        assert_eq!(encode_mulaw(-4000) & 0x80, 0);

        assert_eq!(float_to_s16(f32::NAN), 0);
        assert_eq!(float_to_s16(f32::INFINITY), 0);
        assert_eq!(float_to_s16(f32::NEG_INFINITY), 0);
        assert_eq!(float_to_s16(2.0), 32767);
        assert_eq!(float_to_s16(-2.0), -32767);
    }

    #[test]
    fn triton_0x86_and_0x88_hid_packet_framing_matches_wire_layout() {
        // 0x86 stream config
        let en = encode_triton_pcm_config(
            TRITON_PCM_OP_ENABLE,
            TRITON_PCM_TARGET_GRIPS,
            TRITON_PCM_MODE_8K_MULAW,
            64,
        );
        assert_eq!(en.len(), 64);
        assert_eq!(&en[0..4], &[0x86, 2, 2, 8]);
        assert!(en[4..].iter().all(|&b| b == 0));

        // 0x88 s16 packet: 15 frames, len=30, left at 2..32, right ALWAYS at 33..63
        let mut s16_frames = [[0i16; 2]; 15];
        s16_frames[0] = [0x1234, -0x0102];
        s16_frames[14] = [0x5678, 0x2211];
        let pkt_s16 = encode_triton_pcm_s16_packet(&s16_frames);
        assert_eq!(pkt_s16[0], 0x88);
        assert_eq!(pkt_s16[1], 30);
        assert_eq!(&pkt_s16[2..4], &0x1234i16.to_le_bytes());
        assert_eq!(&pkt_s16[33..35], &(-0x0102i16).to_le_bytes());
        assert_eq!(&pkt_s16[30..32], &0x5678i16.to_le_bytes());
        assert_eq!(&pkt_s16[61..63], &0x2211i16.to_le_bytes());
        assert_eq!(pkt_s16[32], 0x00, "unused byte 32 must stay zero");
        assert_eq!(pkt_s16[63], 0x00, "unused byte 63 must stay zero");

        // 0x88 mu-law packet with short tail: MUST pad tail with 0xFF (silence), NEVER 0x00
        let short_frames = [[32767i16, -32767i16], [0, 0]];
        let pkt_mu = encode_triton_pcm_mulaw_packet(&short_frames);
        assert_eq!(pkt_mu[0], 0x88);
        assert_eq!(pkt_mu[1], 31);
        assert_eq!(pkt_mu[2], 0x80);
        assert_eq!(pkt_mu[33], 0x00);
        assert_eq!(pkt_mu[3], 0xFF);
        assert_eq!(pkt_mu[34], 0xFF);
        assert!(pkt_mu[4..33].iter().all(|&b| b == 0xFF));
        assert!(pkt_mu[35..64].iter().all(|&b| b == 0xFF));

        // Period math matches 8 kHz clock
        assert_eq!(
            ActiveLane::TritonPcmS16.pcm_period_us(),
            (PCM_S16_FRAMES_PER_PACKET as u64) * 1_000_000 / 8_000
        );
        assert_eq!(
            ActiveLane::TritonPcmMuLaw.pcm_period_us(),
            (PCM_MULAW_FRAMES_PER_PACKET as u64) * 1_000_000 / 8_000
        );
    }

    #[test]
    fn triton_0x83_and_deck_0xea_0x8f_packet_framing() {
        let tone = encode_triton_lfo_tone(TRITON_ACTUATOR_LEFT_GRIP, -6, 160, 40, 0, 0, 64);
        assert_eq!(tone.len(), 64);
        assert_eq!(tone[0], 0x83);
        assert_eq!(tone[1], 3);
        assert_eq!(tone[2], (-6i8) as u8);
        assert_eq!(u16::from_le_bytes([tone[3], tone[4]]), 160);
        assert_eq!(u16::from_le_bytes([tone[5], tone[6]]), 40);

        let stop = encode_triton_lfo_stop(TRITON_ACTUATOR_RIGHT_GRIP, 64);
        assert_eq!(stop[0], 0x83);
        assert_eq!(stop[1], 4);
        assert_eq!(stop[2], 0x80);
        assert_eq!(stop[6], 0x80);

        let clr = encode_triton_rumble_clear(64);
        assert_eq!(clr[0], 0x80);
        assert!(clr[1..].iter().all(|&b| b == 0));

        let deck = encode_deck_haptic_cmd(1, 3, -3, 180, 25, 0, 0);
        assert_eq!(deck[0], 0x00);
        assert_eq!(deck[1], 0xEA);
        assert_eq!(deck[2], 14);
        assert_eq!(deck[3], 1);
        assert_eq!(deck[4], 3);
        assert_eq!(deck[6], (-3i8) as u8);
        assert_eq!(u16::from_le_bytes([deck[7], deck[8]]), 180);
        assert_eq!(i16::from_le_bytes([deck[9], deck[10]]), 25);

        let pulse = encode_haptic_pulse_feature(1, 1500, 3500, 4);
        assert_eq!(pulse[0], 0x00);
        assert_eq!(pulse[1], 0x8F);
        assert_eq!(pulse[2], 7);
        assert_eq!(pulse[3], 1);
        assert_eq!(u16::from_le_bytes([pulse[4], pulse[5]]), 1500);
        assert_eq!(u16::from_le_bytes([pulse[6], pulse[7]]), 3500);
        assert_eq!(u16::from_le_bytes([pulse[8], pulse[9]]), 4);
    }

    #[test]
    fn butterworth4_lpf_attenuates_3db_at_cutoff_and_24db_an_octave_above() {
        let measure_gain = |freq_hz: f32| -> f32 {
            let mut lpf = Butterworth4Stereo::new(48_000.0, 250.0);
            let mut peak = 0.0f32;
            for i in 0..9600 {
                let s = (TAU * freq_hz * i as f32 / 48_000.0).sin();
                let out = lpf.process([s, s])[0];
                if i >= 4800 {
                    peak = peak.max(out.abs());
                }
            }
            peak
        };
        let passband = measure_gain(60.0);
        let at_cutoff = measure_gain(250.0);
        let one_octave = measure_gain(500.0);
        let nyquist_8k = measure_gain(4000.0);

        assert!(passband > 0.99, "passband 60 Hz should pass cleanly: {passband}");
        assert!(
            (at_cutoff - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.03,
            "cutoff 250 Hz should be ~-3 dB (0.707), got {at_cutoff}"
        );
        // 4th-order Butterworth one octave above cutoff: 1 / sqrt(1 + 2^8) = 0.0624 (-24.1 dB)
        assert!(
            (one_octave - 0.0624).abs() < 0.015,
            "500 Hz should be ~-24 dB (0.062), got {one_octave}"
        );
        assert!(
            nyquist_8k < 0.001,
            "4 kHz Nyquist must be strongly suppressed before 6:1 downsample: {nyquist_8k}"
        );
    }

    #[test]
    fn downsampler_decimates_48k_to_8k_and_bounds_pending_queue() {
        let mut ds = TritonPcmDownsampler::new(250.0);
        let mut pending = VecDeque::new();
        let mut block = [[0.0f32; 2]; 480]; // 10 ms @ 48 kHz -> 80 frames @ 8 kHz
        for (i, f) in block.iter_mut().enumerate() {
            let l = 0.5 * (TAU * 120.0 * i as f32 / 48_000.0).sin();
            let r = 0.25 * (TAU * 120.0 * i as f32 / 48_000.0).sin();
            *f = [l, r];
        }
        let (n, audible) = ds.process_block(&block, &mut pending);
        assert_eq!(n, 80);
        assert!(audible);
        assert_eq!(pending.len(), 80);

        // Push 10 more ticks (800 frames) -> pending must stay capped at PCM_PENDING_CAP_FRAMES (320).
        for _ in 0..10 {
            ds.process_block(&block, &mut pending);
        }
        assert_eq!(pending.len(), PCM_PENDING_CAP_FRAMES);
    }

    #[test]
    fn four_motor_fusion_isolates_trigger_sides_and_ducks_for_pad_haptics() {
        let mut fusion = SteamRumbleFusion::new();
        let mut peak_l = 0.0f32;
        let mut peak_r = 0.0f32;
        // Left trigger only: left actuator should dominate right actuator.
        for _ in 0..1000 {
            let [l, r] = fusion.process_sample(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.65);
            peak_l = peak_l.max(l.abs());
            peak_r = peak_r.max(r.abs());
        }
        assert!(peak_l > 0.35 && peak_l > peak_r * 4.0, "left_trigger must localize left: L={peak_l} R={peak_r}");

        // Right trigger only: right actuator should dominate left actuator.
        let mut fusion_r = SteamRumbleFusion::new();
        let mut peak_l2 = 0.0f32;
        let mut peak_r2 = 0.0f32;
        for _ in 0..1000 {
            let [l, r] = fusion_r.process_sample(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.65);
            peak_l2 = peak_l2.max(l.abs());
            peak_r2 = peak_r2.max(r.abs());
        }
        assert!(peak_r2 > 0.35 && peak_r2 > peak_l2 * 4.0, "right_trigger must localize right: L={peak_l2} R={peak_r2}");

        // Loud PadHaptics + max rumble stays bounded strictly within [-1.0, 1.0] (no hard clip).
        let mut fusion_lim = SteamRumbleFusion::new();
        for i in 0..1000 {
            let pad = 0.95 * (TAU * 90.0 * i as f32 / 48_000.0).sin();
            let [l, r] = fusion_lim.process_sample(pad, -pad, 1.0, 1.0, 1.0, 1.0, 1.0);
            assert!(l.abs() < 1.0 && r.abs() < 1.0, "soft limiter must keep samples < 1.0: {l}, {r}");
        }
    }

    #[test]
    fn lra_synthesizer_tracks_dominant_frequency_envelope_and_transients() {
        let mut synth = LraSynthesizer::new();
        // Silence -> None gain_db
        let silence = [[0.0f32; 2]; 480];
        let (sl, sr) = synth.analyze_stereo(&silence);
        assert_eq!(sl.gain_db, None);
        assert_eq!(sr.gain_db, None);
        assert!(!sl.transient);

        // 160 Hz left, 90 Hz right -> tracks distinct L/R frequencies & onset transient
        let mut stereo = [[0.0f32; 2]; 960]; // 20 ms
        for (i, f) in stereo.iter_mut().enumerate() {
            let t = i as f32 / 48_000.0;
            f[0] = 0.8 * (TAU * 160.0 * t).sin();
            f[1] = 0.4 * (TAU * 90.0 * t).sin();
        }
        let (l1, r1) = synth.analyze_stereo(&stereo);
        assert!(l1.transient, "sudden burst from silence must flag transient onset");
        assert!(l1.gain_db.is_some() && r1.gain_db.is_some());
        assert!(l1.gain_db.unwrap() > r1.gain_db.unwrap(), "louder left must have higher dB");
        assert!(l1.gain_db.unwrap() <= 0, "gain_db must never exceed 0 dB unity");

        // Run a few steady blocks so smoothed frequency converges cleanly.
        let mut l_steady = l1;
        let mut r_steady = r1;
        for _ in 0..6 {
            let (l, r) = synth.analyze_stereo(&stereo);
            l_steady = l;
            r_steady = r;
        }
        assert!(
            (i32::from(l_steady.freq_hz) - 160).abs() <= 20,
            "left ZCR should track ~160 Hz, got {}",
            l_steady.freq_hz
        );
        assert!(
            (i32::from(r_steady.freq_hz) - 90).abs() <= 20,
            "right ZCR should track ~90 Hz, got {}",
            r_steady.freq_hz
        );
        assert!(!l_steady.transient, "steady tone should no longer flag transient");
        assert!(LraSynthesizer::grip_freq(160) > 160);
    }

    #[test]
    fn arm_retry_gate_enforces_250ms_cooldown() {
        assert!(should_retry_pcm_arm(0, None));
        assert!(!should_retry_pcm_arm(100, Some(0)));
        assert!(!should_retry_pcm_arm(249, Some(0)));
        assert!(should_retry_pcm_arm(250, Some(0)));
        assert!(should_retry_pcm_arm(1000, Some(500)));
    }

    #[test]
    fn puck_slot_and_0xb4_wireless_state_parsing() {
        assert_eq!(parse_puck_slot_from_path("\\\\?\\hid#vid_28de&pid_1304&mi_02#7"), Some(0));
        assert_eq!(parse_puck_slot_from_path("\\\\?\\hid#vid_28de&pid_1304&mi_03#7"), Some(1));
        assert_eq!(parse_puck_slot_from_path("\\\\?\\hid#vid_28de&pid_1304&mi_04#7"), Some(2));
        assert_eq!(parse_puck_slot_from_path("\\\\?\\hid#vid_28de&pid_1304&mi_05#7"), Some(3));
        assert_eq!(parse_puck_slot_from_path("\\\\?\\hid#vid_28de&pid_1304&mi_01#7"), None);

        let q = encode_puck_wireless_state_query(65);
        assert_eq!(q.len(), 65);
        assert_eq!(&q[..3], &[0x01, FEATURE_ID_DONGLE_WIRELESS_STATE, 0x00]);

        let mut connected = [0u8; 65];
        connected[..4].copy_from_slice(&[0x01, FEATURE_ID_DONGLE_WIRELESS_STATE, 0x01, TRITON_WIRELESS_CONNECTED]);
        assert_eq!(parse_puck_wireless_state(&connected), Some(true));

        let mut disconnected = [0u8; 65];
        disconnected[..4].copy_from_slice(&[0x01, FEATURE_ID_DONGLE_WIRELESS_STATE, 0x01, TRITON_WIRELESS_DISCONNECTED]);
        assert_eq!(parse_puck_wireless_state(&disconnected), Some(false));

        let wrong_cmd = [0x01, 0x83, 0x01, 0x02];
        assert_eq!(parse_puck_wireless_state(&wrong_cmd), None);
        assert_eq!(parse_puck_wireless_state(&[0x01, 0xB4, 0x01]), None);
    }

    #[test]
    fn gain_db_parser_precedence_and_clamping() {
        assert_eq!(parse_gain_db(None, None), DEFAULT_GAIN_DB);
        assert_eq!(parse_gain_db(None, Some("12")), 12.0);
        assert_eq!(parse_gain_db(Some("15.5"), Some("12")), 15.5);
        assert_eq!(parse_gain_db(Some("99"), None), 24.0);
        assert_eq!(parse_gain_db(Some("-99"), None), -24.0);
        assert_eq!(parse_gain_db(Some("nan"), Some("6")), 6.0);
    }

    #[test]
    fn pre_lpf_prevents_out_of_band_pad_haptics_from_ducking_rumble() {
        // Out-of-band 1.5 kHz PadHaptics filtered at 250 Hz before fusion should leave
        // SetRumbleState unducked, matching pure rumble within a few percent.
        let mut ds_oob = TritonPcmDownsampler::new(250.0);
        let mut fusion_oob = SteamRumbleFusion::new();
        let mut fusion_ref = SteamRumbleFusion::new();
        let mut buf_oob = [[0.0f32; 2]; 960];
        let mut peak_oob = 0.0f32;
        let mut peak_ref = 0.0f32;
        for i in 0..960 {
            let t = i as f32 / 48_000.0;
            let oob = 0.9 * (TAU * 1500.0 * t).sin();
            let lp = ds_oob.filter_sample([oob, oob]);
            let y_oob = fusion_oob.process_sample(lp[0], lp[1], 1.0, 0.0, 0.0, 0.0, 0.65);
            let y_ref = fusion_ref.process_sample(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.65);
            buf_oob[i] = y_oob;
            if i >= 480 {
                peak_oob = peak_oob.max(y_oob[0].abs());
                peak_ref = peak_ref.max(y_ref[0].abs());
            }
        }
        assert!(
            (peak_oob - peak_ref).abs() < 0.03,
            "out-of-band 1.5 kHz PadHaptics must not duck rumble: oob={peak_oob} ref={peak_ref}"
        );
        let mut pending = VecDeque::new();
        let (n, audible) = ds_oob.decimate_block(&buf_oob, &mut pending);
        assert_eq!(n, 160);
        assert!(audible);
    }
}
