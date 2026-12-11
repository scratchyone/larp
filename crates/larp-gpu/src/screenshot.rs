//! Screenshots the title asks the system for (`XAppCaptureTakeScreenshot`,
//! `larp_hle`'s capture area): the next frame presented, read back whole
//! as it goes to the screen, at full size, as an 8-bit sRGB PNG. An HDR10
//! or scRGB frame is tone-mapped to SDR: the title's SDR interface white
//! ([`crate::hdr::paper_white`]) is SDR white, and highlights above it
//! roll off smoothly instead of clipping. An HDR frame is also kept as it
//! was shown, in two files: a 16-bit PQ Rec.2020 PNG that says so
//! (`cICP`, `mDCv`, `cLLi`; [`encode_png_pq`]) and a JPEG XR file of scRGB
//! half floats ([`encode_jxr`], Windows' HDR screenshot format).
//!
//! [`request`] asks for a shot and gives its ticket; the present
//! ([`claim`]) reads the frame back on a list of its own that it waits
//! for, the rows are encoded on a thread of their own, and [`wait`] gives
//! the PNG for the ticket.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;

/// `LARP_SCREENSHOT_EXTRAS` (off by default until a boot has taken a photo with it; `1` turns it on): HDR frames also kept as shown
/// ([`Shot::hdr_png`], [`Shot::jxr`]), the note at the top when a shot is
/// saved, and the take answering before the files are written. Off, a shot
/// is one SDR PNG, saved before the take answers, with no note.
pub fn extras() -> bool {
    static EXTRAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EXTRAS.get_or_init(|| larp_core::switch::flag("LARP_SCREENSHOT_EXTRAS", false))
}

/// A screenshot taken: the PNG file's bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shot {
    pub width: u32,
    pub height: u32,
    /// Whether the frame was HDR (tone-mapped for the PNG).
    pub hdr: bool,
    pub png: Vec<u8>,
    /// An HDR frame as it was shown: a 16-bit PNG in Rec.2020 primaries
    /// with the PQ curve, said so by its `cICP` chunk, with its light
    /// levels (`cLLi`) and mastering display (`mDCv`).
    pub hdr_png: Option<Vec<u8>>,
    /// An HDR frame as a JPEG XR file (scRGB half floats, as the Xbox Game
    /// Bar and Windows save HDR shots); `None` for SDR, or where Windows
    /// had no JPEG XR encoder.
    pub jxr: Option<Vec<u8>>,
}

/// A shot asked for, taken or failed.
#[derive(Default)]
struct State {
    /// The last ticket given.
    last: u64,
    /// The ticket the next present is to take, if any.
    asked: Option<u64>,
    /// Finished tickets, newest last (a few kept).
    done: Vec<(u64, Result<Arc<Shot>, String>)>,
    /// Tickets whose frame has been read back (still encoding, or done),
    /// newest last (a few kept).
    read: Vec<u64>,
}

static STATE: Mutex<State> = Mutex::new(State { last: 0, asked: None, done: Vec::new(), read: Vec::new() });
static READY: Condvar = Condvar::new();
/// [`State::asked`] is set, for the present to look at without the lock.
static ASKED: AtomicBool = AtomicBool::new(false);
/// The thread that presented last (0 before the first present).
static PRESENTER: AtomicU32 = AtomicU32::new(0);
/// Finished tickets kept for [`wait`].
const KEPT: usize = 8;

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Asks for the next presented frame; its ticket. A shot already asked for
/// and not yet taken is shared.
pub fn request() -> u64 {
    let mut s = state();
    if let Some(ticket) = s.asked {
        return ticket;
    }
    s.last += 1;
    let ticket = s.last;
    s.asked = Some(ticket);
    ASKED.store(true, Ordering::Release);
    ticket
}

/// No longer wanted: not taken if not yet, and forgotten.
pub fn cancel(ticket: u64) {
    let mut s = state();
    if s.asked == Some(ticket) {
        s.asked = None;
        ASKED.store(false, Ordering::Release);
    }
    s.done.retain(|(t, _)| *t != ticket);
}

/// The shot of `ticket`, waiting up to `timeout` for it.
pub fn wait(ticket: u64, timeout: Duration) -> Result<Arc<Shot>, String> {
    let until = Instant::now() + timeout;
    let mut s = state();
    loop {
        if let Some((_, result)) = s.done.iter().find(|(t, _)| *t == ticket) {
            return result.clone();
        }
        if ticket == 0 || ticket > s.last {
            return Err("no such screenshot".into());
        }
        let left = until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(format!("no frame was presented and saved within {} ms", timeout.as_millis()));
        }
        s = READY.wait_timeout(s, left).unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// Whether the calling thread is the one that presents: a wait for a shot
/// there would wait for a present that cannot come.
pub fn on_presenting_thread() -> bool {
    let presenter = PRESENTER.load(Ordering::Relaxed);
    presenter != 0 && presenter == current_thread()
}

fn current_thread() -> u32 {
    // SAFETY: no preconditions.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

/// Waits up to `timeout` for the frame of `ticket` to be read back (or
/// for the shot to have failed): from then on what the screen shows no
/// longer matters to it. False if it was not within `timeout`.
pub fn wait_read(ticket: u64, timeout: Duration) -> bool {
    let until = Instant::now() + timeout;
    let mut s = state();
    loop {
        if s.read.contains(&ticket) || s.done.iter().any(|(t, _)| *t == ticket) {
            return true;
        }
        if ticket == 0 || ticket > s.last {
            return false;
        }
        let left = until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return false;
        }
        s = READY.wait_timeout(s, left).unwrap_or_else(|e| e.into_inner()).0;
    }
}

fn mark_read(ticket: u64) {
    let mut s = state();
    s.read.push(ticket);
    let extra = s.read.len().saturating_sub(KEPT);
    s.read.drain(..extra);
    drop(s);
    READY.notify_all();
}

fn finish(ticket: u64, result: Result<Shot, String>) {
    let mut s = state();
    s.done.push((ticket, result.map(Arc::new)));
    let extra = s.done.len().saturating_sub(KEPT);
    s.done.drain(..extra);
    drop(s);
    READY.notify_all();
}

/// A shot the present is taking. Dropped untaken (the present stepped
/// aside before reading the frame back), the next present takes it.
pub(crate) struct Claim(u64);

impl Drop for Claim {
    fn drop(&mut self) {
        if self.0 == 0 {
            return;
        }
        let mut s = state();
        if s.asked.is_none() {
            s.asked = Some(self.0);
            ASKED.store(true, Ordering::Release);
        }
    }
}

/// The note a saved shot shows at the top: its number and when it came.
static TOAST: Mutex<Option<(u64, Instant)>> = Mutex::new(None);
/// [`TOAST`] holds a note, for the present to look at without the lock.
static TOASTING: AtomicBool = AtomicBool::new(false);
/// How long the note of a saved shot shows.
const TOAST_FOR: Duration = Duration::from_secs(3);

/// Shows `text` at the top of the picture for a few seconds (larp's own
/// overlay, which no shot holds): the note that a shot is saved.
pub fn toast(text: &str) {
    let mut toast = TOAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((number, _)) = toast.take() {
        crate::overlay::hide_top_if(number);
    }
    *toast = crate::overlay::toast_at_top(text).map(|number| (number, Instant::now()));
    TOASTING.store(toast.is_some(), Ordering::Release);
}

fn toast_turn() {
    if !TOASTING.load(Ordering::Acquire) {
        return;
    }
    let mut toast = TOAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((number, at)) = *toast
        && at.elapsed() >= TOAST_FOR
    {
        crate::overlay::hide_top_if(number);
        *toast = None;
        TOASTING.store(false, Ordering::Release);
    }
}

/// At a present: the shot asked for, if any, now this frame's.
pub(crate) fn claim() -> Option<Claim> {
    PRESENTER.store(current_thread(), Ordering::Relaxed);
    toast_turn();
    if !ASKED.load(Ordering::Acquire) {
        return None;
    }
    let mut s = state();
    let ticket = s.asked.take()?;
    ASKED.store(false, Ordering::Release);
    Some(Claim(ticket))
}

impl Claim {
    /// The frame, read back ([`crate::capture::read_back`]) by a list that
    /// has run, in the swap chain's `color_space`; `None` if it could not
    /// be read back. Encoded on a thread of its own.
    pub(crate) fn taken(
        mut self,
        read: Option<&(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
        color_space: i32,
    ) {
        let ticket = std::mem::take(&mut self.0);
        let Some((buffer, footprint)) = read else {
            tracing::warn!(ticket, "screenshot: the frame could not be read back");
            finish(ticket, Err("the frame could not be read back".into()));
            return;
        };
        let f = footprint.Footprint;
        let (width, height, pitch) = (f.Width, f.Height, f.RowPitch as usize);
        let len = pitch * height as usize;
        let mut data = std::ptr::null_mut();
        // SAFETY: the list that copied into the buffer has run (the frame
        // was sent on a list of its own and waited for); the mapping spans
        // the footprint's rows.
        let rows = unsafe {
            if let Err(e) = buffer.Map(0, None, Some(&mut data)) {
                tracing::warn!(ticket, error = %e, "screenshot: the read-back frame could not be mapped");
                finish(ticket, Err(format!("map: {e}")));
                return;
            }
            let rows = std::slice::from_raw_parts(data.cast::<u8>(), len).to_vec();
            buffer.Unmap(0, None);
            rows
        };
        mark_read(ticket);
        let format = f.Format.0 as u32;
        let paper_white = if color_space == SPACE_SDR { 0.0 } else { crate::hdr::paper_white() };
        let encode = move || {
            let started = Instant::now();
            let hdr = color_space != SPACE_SDR;
            let hdr_files = hdr && extras();
            let result = std::thread::scope(|scope| {
                let pq = hdr_files.then(|| {
                    scope.spawn(|| {
                        to_pq16(format, color_space, width, height, pitch, &rows)
                            .map(|(rgb, levels)| encode_png_pq(width, height, &rgb, levels))
                    })
                });
                let jxr = hdr_files.then(|| {
                    scope.spawn(|| {
                        let half = to_scrgb_half(format, color_space, width, height, pitch, &rows)?;
                        encode_jxr(width, height, &half)
                            .inspect_err(|error| tracing::warn!(ticket, %error, "screenshot: no JPEG XR file"))
                            .ok()
                    })
                });
                let sdr = to_srgb8(format, color_space, width, height, pitch, &rows, paper_white)
                    .map(|rgb| encode_png(width, height, &rgb));
                let hdr_png = pq.and_then(|h| h.join().ok().flatten());
                let jxr = jxr.and_then(|h| h.join().ok().flatten());
                sdr.map(|png| Shot { width, height, hdr, png, hdr_png, jxr })
            })
            .ok_or_else(|| format!("swap chain format {format} in colour space {color_space} is not one a screenshot is made of"));
            match &result {
                Ok(shot) => tracing::info!(
                    ticket,
                    width,
                    height,
                    hdr = shot.hdr,
                    bytes = shot.png.len(),
                    hdr_png_bytes = shot.hdr_png.as_ref().map_or(0, Vec::len),
                    jxr_bytes = shot.jxr.as_ref().map_or(0, Vec::len),
                    ms = started.elapsed().as_millis() as u64,
                    "screenshot: frame taken"
                ),
                Err(error) => tracing::warn!(ticket, %error, "screenshot: frame not taken"),
            }
            finish(ticket, result);
        };
        if let Err(e) = std::thread::Builder::new().name("screenshot".into()).spawn(encode) {
            finish(ticket, Err(format!("no thread to encode it: {e}")));
        }
    }
}

/// `DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709`.
pub const SPACE_SDR: i32 = 0;
/// `DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709` (scRGB).
pub const SPACE_SCRGB: i32 = 1;
/// `DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020` (HDR10).
pub const SPACE_HDR10: i32 = 12;

const RGBA8: u32 = 28;
const RGBA8_SRGB: u32 = 29;
const BGRA8: u32 = 87;
const BGRA8_SRGB: u32 = 91;
const RGB10A2: u32 = 24;
const RGBA16F: u32 = 10;

/// Swap chain rows (`pitch` bytes apart) as tightly packed 8-bit sRGB
/// RGB; `None` for a format a swap chain does not have. HDR frames
/// (`color_space` HDR10 or scRGB) are tone-mapped with `paper_white` nits
/// as SDR white.
pub fn to_srgb8(
    format: u32,
    color_space: i32,
    width: u32,
    height: u32,
    pitch: usize,
    rows: &[u8],
    paper_white: f32,
) -> Option<Vec<u8>> {
    let (w, h) = (width as usize, height as usize);
    let bytes = match format {
        RGBA8 | RGBA8_SRGB | BGRA8 | BGRA8_SRGB | RGB10A2 => 4,
        RGBA16F => 8,
        _ => return None,
    };
    if w == 0 || h == 0 || pitch < w * bytes || rows.len() < pitch * (h - 1) + w * bytes {
        return None;
    }
    let mut out = Vec::with_capacity(w * h * 3);
    let row = |y: usize| &rows[y * pitch..y * pitch + w * bytes];
    match (format, color_space) {
        (RGBA8 | RGBA8_SRGB, _) => {
            for y in 0..h {
                for p in row(y).chunks_exact(4) {
                    out.extend_from_slice(&p[..3]);
                }
            }
        }
        (BGRA8 | BGRA8_SRGB, _) => {
            for y in 0..h {
                for p in row(y).chunks_exact(4) {
                    out.extend([p[2], p[1], p[0]]);
                }
            }
        }
        (RGB10A2, SPACE_HDR10) => {
            let map = ToneMap::new(paper_white);
            let nits: Vec<f32> = (0..1024u16).map(|code| pq_to_nits(f32::from(code) / 1023.0)).collect();
            for y in 0..h {
                for p in row(y).chunks_exact(4) {
                    let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                    let c = |shift: u32| nits[((v >> shift) & 0x3ff) as usize];
                    out.extend(map.pixel(bt2020_to_bt709([c(0), c(10), c(20)])));
                }
            }
        }
        (RGB10A2, _) => {
            for y in 0..h {
                for p in row(y).chunks_exact(4) {
                    let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                    let c = |shift: u32| ((((v >> shift) & 0x3ff) * 255 + 511) / 1023) as u8;
                    out.extend([c(0), c(10), c(20)]);
                }
            }
        }
        (RGBA16F, SPACE_SDR) => {
            for y in 0..h {
                for p in row(y).chunks_exact(8) {
                    let c = |i: usize| unit_to_u8(half_to_f32(u16::from_le_bytes([p[i], p[i + 1]])));
                    out.extend([c(0), c(2), c(4)]);
                }
            }
        }
        (RGBA16F, _) => {
            // scRGB: linear BT.709, 1.0 is 80 nits.
            let map = ToneMap::new(paper_white);
            for y in 0..h {
                for p in row(y).chunks_exact(8) {
                    let c = |i: usize| half_to_f32(u16::from_le_bytes([p[i], p[i + 1]])) * 80.0;
                    out.extend(map.pixel([c(0), c(2), c(4)]));
                }
            }
        }
        _ => return None,
    }
    Some(out)
}

/// SMPTE ST 2084 code (0..=1) to nits.
pub fn pq_to_nits(e: f32) -> f32 {
    let p = e.clamp(0.0, 1.0).powf(1.0 / 78.843_75);
    let num = (p - 0.835_937_5).max(0.0);
    let den = 18.851_563 - 18.6875 * p;
    10000.0 * (num / den).powf(1.0 / 0.159_301_76)
}

/// Linear BT.2020 RGB to linear BT.709 RGB (ITU-R BT.2087).
pub fn bt2020_to_bt709([r, g, b]: [f32; 3]) -> [f32; 3] {
    [
        1.660_491 * r - 0.587_641_1 * g - 0.072_849_9 * b,
        -0.124_550_5 * r + 1.132_899_9 * g - 0.008_349_4 * b,
        -0.018_150_8 * r - 0.100_578_9 * g + 1.118_729_7 * b,
    ]
}

/// Linear BT.709 RGB to linear BT.2020 RGB (ITU-R BT.2087).
pub fn bt709_to_bt2020([r, g, b]: [f32; 3]) -> [f32; 3] {
    [
        0.627_403_9 * r + 0.329_283_04 * g + 0.043_313_06 * b,
        0.069_097_29 * r + 0.919_540_4 * g + 0.011_362_32 * b,
        0.016_391_44 * r + 0.088_013_31 * g + 0.895_595_3 * b,
    ]
}

/// Nits to a SMPTE ST 2084 code (0..=1).
pub fn nits_to_pq(nits: f32) -> f32 {
    let y = (nits / 10000.0).clamp(0.0, 1.0).powf(0.159_301_76);
    ((0.835_937_5 + 18.851_563 * y) / (1.0 + 18.6875 * y)).powf(78.843_75)
}

/// An f32 as a half float, rounded to nearest even; past the largest half,
/// infinity; NaN stays NaN.
pub fn f32_to_half(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let man = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = m >> shift;
        let rest = m & ((1 << shift) - 1);
        let mid = 1 << (shift - 1);
        let round = rest > mid || (rest == mid && half & 1 == 1);
        return sign | (half + u32::from(round)) as u16;
    }
    let half = ((e as u32) << 10) | (man >> 13);
    let rest = man & 0x1fff;
    let round = rest > 0x1000 || (rest == 0x1000 && half & 1 == 1);
    sign | (half + u32::from(round)) as u16
}

fn half_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((h >> 10) & 0x1f);
    let man = f32::from(h & 0x3ff);
    sign * match exp {
        0 => man * 2f32.powi(-24),
        31 => if man == 0.0 { f32::INFINITY } else { 0.0 },
        _ => (1.0 + man / 1024.0) * 2f32.powi(exp - 15),
    }
}

/// A value already sRGB-encoded (0..=1) as 8 bits.
fn unit_to_u8(v: f32) -> u8 {
    if v.is_nan() { 0 } else { (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8 }
}

/// HDR light (nits, BT.709 primaries) to 8-bit sRGB: `paper_white` nits
/// are SDR white; up to [`KNEE`] of it the light is kept as it is, above
/// it the brightest channel rolls off towards white (an exponential
/// shoulder, smooth at the knee), the channels scaled together so hues
/// stay. Colours outside BT.709 are clipped at zero.
pub struct ToneMap {
    scale: f32,
    srgb: Vec<u8>,
}

/// The share of SDR white kept unchanged.
pub const KNEE: f32 = 0.75;
const SRGB_STEPS: usize = 16384;

impl ToneMap {
    pub fn new(paper_white: f32) -> ToneMap {
        let srgb = (0..=SRGB_STEPS)
            .map(|i| {
                let l = i as f32 / SRGB_STEPS as f32;
                let v = if l <= 0.003_130_8 { 12.92 * l } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
                unit_to_u8(v)
            })
            .collect();
        ToneMap { scale: 1.0 / paper_white.max(1.0), srgb }
    }

    /// The curve on the brightest channel (relative to SDR white).
    pub fn curve(x: f32) -> f32 {
        if x <= KNEE { x } else { KNEE + (1.0 - KNEE) * (1.0 - (-(x - KNEE) / (1.0 - KNEE)).exp()) }
    }

    pub fn pixel(&self, nits: [f32; 3]) -> [u8; 3] {
        let rgb = nits.map(|c| if c.is_finite() { (c * self.scale).max(0.0) } else { 0.0 });
        let top = rgb[0].max(rgb[1]).max(rgb[2]);
        let k = if top > KNEE { Self::curve(top) / top } else { 1.0 };
        rgb.map(|c| self.srgb[((c * k).min(1.0) * SRGB_STEPS as f32 + 0.5) as usize])
    }
}

/// Tightly packed 8-bit RGB rows as a PNG file (each row's filter chosen
/// by the least sum of absolute differences, as libpng does), said to be
/// sRGB.
pub fn encode_png(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    encode_png_with(width, height, 8, rgb, &[(b"sRGB", vec![0])])
}

/// Tightly packed RGB rows of `depth` bits a channel (8, or 16 big-endian)
/// as a PNG file, with `chunks` between its header and its pixels.
pub fn encode_png_with(width: u32, height: u32, depth: u8, rgb: &[u8], chunks: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
    let bpp = 3 * usize::from(depth / 8);
    let stride = width as usize * bpp;
    let mut raw = Vec::with_capacity((stride + 1) * height as usize);
    let mut candidate = vec![0u8; stride];
    let mut best = vec![0u8; stride];
    let zero = vec![0u8; stride];
    for y in 0..height as usize {
        let row = &rgb[y * stride..(y + 1) * stride];
        let up = if y == 0 { &zero[..] } else { &rgb[(y - 1) * stride..y * stride] };
        let mut best_kind = 0u8;
        let mut best_cost = u64::MAX;
        for kind in 0..5u8 {
            for x in 0..stride {
                let a = if x >= bpp { row[x - bpp] } else { 0 };
                let b = up[x];
                let c = if x >= bpp { up[x - bpp] } else { 0 };
                let predicted = match kind {
                    0 => 0,
                    1 => a,
                    2 => b,
                    3 => ((u16::from(a) + u16::from(b)) / 2) as u8,
                    _ => paeth(a, b, c),
                };
                candidate[x] = row[x].wrapping_sub(predicted);
            }
            let cost: u64 = candidate.iter().map(|&v| u64::from((v as i8).unsigned_abs())).sum();
            if cost < best_cost {
                best_cost = cost;
                best_kind = kind;
                std::mem::swap(&mut best, &mut candidate);
            }
        }
        raw.push(best_kind);
        raw.extend_from_slice(&best);
    }
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::with_capacity(13);
    header.extend(width.to_be_bytes());
    header.extend(height.to_be_bytes());
    header.extend([depth, 2, 0, 0, 0]); // RGB
    chunk(&mut png, b"IHDR", &header);
    for (kind, data) in chunks {
        chunk(&mut png, kind, data);
    }
    let mut compressed = vec![0u8; zlib_rs::compress_bound(raw.len())];
    let (idat, rc) = zlib_rs::compress_slice(&mut compressed, &raw, zlib_rs::DeflateConfig::new(6));
    debug_assert_eq!(rc, zlib_rs::ReturnCode::Ok);
    chunk(&mut png, b"IDAT", idat);
    chunk(&mut png, b"IEND", &[]);
    png
}

/// An HDR frame's light: the brightest channel of its brightest pixel and
/// the mean over the frame of each pixel's brightest channel, in nits
/// (CTA-861.3 MaxCLL and MaxFALL).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Levels {
    pub max_cll: f32,
    pub max_fall: f32,
}

/// Swap chain rows of an HDR frame (HDR10 or scRGB) as tightly packed
/// 16-bit big-endian RGB in Rec.2020 primaries with the PQ curve, and the
/// frame's [`Levels`]; `None` for an SDR frame or another format. HDR10
/// keeps its codes exactly (10 bits widened to 16).
pub fn to_pq16(format: u32, color_space: i32, width: u32, height: u32, pitch: usize, rows: &[u8]) -> Option<(Vec<u8>, Levels)> {
    let (w, h) = (width as usize, height as usize);
    let bytes = match (format, color_space) {
        (RGB10A2, SPACE_HDR10) => 4,
        (RGBA16F, SPACE_SCRGB | SPACE_HDR10) => 8,
        _ => return None,
    };
    if w == 0 || h == 0 || pitch < w * bytes || rows.len() < pitch * (h - 1) + w * bytes {
        return None;
    }
    let mut out = Vec::with_capacity(w * h * 6);
    let (mut max_cll, mut sum) = (0f32, 0f64);
    let row = |y: usize| &rows[y * pitch..y * pitch + w * bytes];
    if format == RGB10A2 {
        let nits: Vec<f32> = (0..1024u16).map(|code| pq_to_nits(f32::from(code) / 1023.0)).collect();
        for y in 0..h {
            for p in row(y).chunks_exact(4) {
                let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                let mut top = 0u32;
                for shift in [0, 10, 20] {
                    let code = (v >> shift) & 0x3ff;
                    top = top.max(code);
                    out.extend((((code << 6) | (code >> 4)) as u16).to_be_bytes());
                }
                let light = nits[top as usize];
                max_cll = max_cll.max(light);
                sum += f64::from(light);
            }
        }
    } else {
        for y in 0..h {
            for p in row(y).chunks_exact(8) {
                let c = |i: usize| {
                    let v = half_to_f32(u16::from_le_bytes([p[i], p[i + 1]])) * 80.0;
                    if v.is_finite() { v } else { 0.0 }
                };
                let rgb = bt709_to_bt2020([c(0), c(2), c(4)]).map(|v| v.clamp(0.0, 10000.0));
                let light = rgb[0].max(rgb[1]).max(rgb[2]);
                max_cll = max_cll.max(light);
                sum += f64::from(light);
                for v in rgb {
                    out.extend(((nits_to_pq(v) * 65535.0 + 0.5) as u16).to_be_bytes());
                }
            }
        }
    }
    Some((out, Levels { max_cll, max_fall: (sum / (w * h) as f64) as f32 }))
}

/// 16-bit PQ Rec.2020 RGB rows ([`to_pq16`]) as a PNG file that says what
/// it holds: `cICP` (BT.2020 primaries, SMPTE ST 2084, RGB, full range),
/// the frame's light levels in `cLLi`, and `mDCv` (BT.2020 primaries and
/// D65 white, 1000 nits peak).
pub fn encode_png_pq(width: u32, height: u32, rgb16: &[u8], levels: Levels) -> Vec<u8> {
    let tenth_millinits = |nits: f32| ((nits.max(0.0) * 10000.0).round().min(u32::MAX as f32) as u32).to_be_bytes();
    let mut clli = Vec::with_capacity(8);
    clli.extend(tenth_millinits(levels.max_cll));
    clli.extend(tenth_millinits(levels.max_fall));
    let mut mdcv = Vec::with_capacity(24);
    for xy in [0.708, 0.292, 0.170, 0.797, 0.131, 0.046, 0.3127, 0.3290] {
        mdcv.extend(((xy / 0.00002f64).round() as u16).to_be_bytes());
    }
    mdcv.extend(tenth_millinits(1000.0));
    mdcv.extend(1u32.to_be_bytes());
    encode_png_with(width, height, 16, rgb16, &[(b"cICP", vec![9, 16, 0, 1]), (b"mDCv", mdcv), (b"cLLi", clli)])
}

/// Swap chain rows of an HDR frame as scRGB: linear Rec.709 half floats
/// (1.0 is 80 nits), RGBA with alpha 1; `None` for SDR or another format.
pub fn to_scrgb_half(format: u32, color_space: i32, width: u32, height: u32, pitch: usize, rows: &[u8]) -> Option<Vec<u16>> {
    let (w, h) = (width as usize, height as usize);
    let bytes = match (format, color_space) {
        (RGB10A2, SPACE_HDR10) => 4,
        (RGBA16F, SPACE_SCRGB | SPACE_HDR10) => 8,
        _ => return None,
    };
    if w == 0 || h == 0 || pitch < w * bytes || rows.len() < pitch * (h - 1) + w * bytes {
        return None;
    }
    let one = f32_to_half(1.0);
    let mut out = Vec::with_capacity(w * h * 4);
    let row = |y: usize| &rows[y * pitch..y * pitch + w * bytes];
    if format == RGB10A2 {
        let nits: Vec<f32> = (0..1024u16).map(|code| pq_to_nits(f32::from(code) / 1023.0)).collect();
        for y in 0..h {
            for p in row(y).chunks_exact(4) {
                let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                let c = |shift: u32| nits[((v >> shift) & 0x3ff) as usize];
                let rgb = bt2020_to_bt709([c(0), c(10), c(20)]);
                out.extend(rgb.map(|v| f32_to_half(v / 80.0)));
                out.push(one);
            }
        }
    } else {
        for y in 0..h {
            for p in row(y).chunks_exact(8) {
                for i in [0, 2, 4] {
                    out.push(u16::from_le_bytes([p[i], p[i + 1]]));
                }
                out.push(one);
            }
        }
    }
    Some(out)
}

/// RGBA half-float scRGB pixels as a JPEG XR file, by the Windows Imaging
/// Component's encoder (Windows' own HDR screenshot format).
pub fn encode_jxr(width: u32, height: u32, rgba_half: &[u16]) -> Result<Vec<u8>, String> {
    use windows::Win32::Graphics::Imaging::*;
    use windows::Win32::System::Com::StructuredStorage::CreateStreamOnHGlobal;
    use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, STREAM_SEEK_END, STREAM_SEEK_SET};
    let stride = width as usize * 8;
    if rgba_half.len() * 2 < stride * height as usize {
        return Err("short pixels".into());
    }
    // SAFETY: COM calls on this thread (initialised here, multithreaded;
    // a thread already initialised otherwise still makes in-process objects
    // that the calls below use only on this thread); the pixels outlive them.
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let e = |what: &'static str| move |err: windows::core::Error| format!("{what}: {err}");
        let factory: IWICImagingFactory =
            CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER).map_err(e("imaging factory"))?;
        let stream = CreateStreamOnHGlobal(Default::default(), true).map_err(e("stream"))?;
        let encoder = factory.CreateEncoder(&GUID_ContainerFormatWmp, std::ptr::null()).map_err(e("JPEG XR encoder"))?;
        encoder.Initialize(&stream, WICBitmapEncoderNoCache).map_err(e("encoder"))?;
        let mut frame = None;
        let mut options = None;
        encoder.CreateNewFrame(&mut frame, &mut options).map_err(e("frame"))?;
        let frame = frame.ok_or("no frame")?;
        frame.Initialize(options.as_ref()).map_err(e("frame options"))?;
        frame.SetSize(width, height).map_err(e("size"))?;
        let mut pixel_format = GUID_WICPixelFormat64bppRGBAHalf;
        frame.SetPixelFormat(&mut pixel_format).map_err(e("pixel format"))?;
        if pixel_format != GUID_WICPixelFormat64bppRGBAHalf {
            return Err(format!("the encoder takes {pixel_format:?}, not RGBA half floats"));
        }
        let bytes = std::slice::from_raw_parts(rgba_half.as_ptr().cast::<u8>(), stride * height as usize);
        frame.WritePixels(height, stride as u32, bytes).map_err(e("pixels"))?;
        frame.Commit().map_err(e("frame commit"))?;
        encoder.Commit().map_err(e("commit"))?;
        let mut len = 0u64;
        stream.Seek(0, STREAM_SEEK_END, Some(&mut len)).map_err(e("seek"))?;
        stream.Seek(0, STREAM_SEEK_SET, None).map_err(e("seek"))?;
        let mut out = vec![0u8; len as usize];
        let mut read = 0u32;
        stream.Read(out.as_mut_ptr().cast(), len as u32, Some(&mut read)).ok().map_err(e("read"))?;
        out.truncate(read as usize);
        Ok(out)
    }
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = i16::from(a) + i16::from(b) - i16::from(c);
    let (pa, pb, pc) = ((p - i16::from(a)).abs(), (p - i16::from(b)).abs(), (p - i16::from(c)).abs());
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

fn chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    png.extend((data.len() as u32).to_be_bytes());
    let start = png.len();
    png.extend(kind);
    png.extend(data);
    let mut crc = !0u32;
    for &b in &png[start..] {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
        }
    }
    png.extend((!crc).to_be_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A PNG's chunks (kind, data), checking each one's CRC.
    fn chunks(png: &[u8]) -> Vec<([u8; 4], Vec<u8>)> {
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        let mut at = 8;
        let mut out = Vec::new();
        while at < png.len() {
            let len = u32::from_be_bytes(png[at..at + 4].try_into().unwrap()) as usize;
            let kind: [u8; 4] = png[at + 4..at + 8].try_into().unwrap();
            let data = png[at + 8..at + 8 + len].to_vec();
            let crc = u32::from_be_bytes(png[at + 8 + len..at + 12 + len].try_into().unwrap());
            let mut check = Vec::new();
            chunk(&mut check, &kind, &data);
            assert_eq!(u32::from_be_bytes(check[check.len() - 4..].try_into().unwrap()), crc);
            out.push((kind, data));
            at += 12 + len;
        }
        out
    }

    /// Decodes an 8-bit RGB PNG made by [`encode_png`].
    fn decode(png: &[u8]) -> (u32, u32, Vec<u8>) {
        let chunks = chunks(png);
        assert_eq!(&chunks[0].0, b"IHDR");
        let w = u32::from_be_bytes(chunks[0].1[..4].try_into().unwrap());
        let h = u32::from_be_bytes(chunks[0].1[4..8].try_into().unwrap());
        assert_eq!(&chunks[0].1[8..], &[8, 2, 0, 0, 0]);
        assert_eq!(&chunks.last().unwrap().0, b"IEND");
        let idat: Vec<u8> = chunks.iter().filter(|(k, _)| k == b"IDAT").flat_map(|(_, d)| d.clone()).collect();
        let stride = w as usize * 3;
        let mut raw = vec![0u8; (stride + 1) * h as usize];
        let (got, rc) = zlib_rs::decompress_slice(&mut raw, &idat, zlib_rs::InflateConfig::default());
        assert_eq!(rc, zlib_rs::ReturnCode::Ok);
        assert_eq!(got.len(), raw.len());
        let mut out = vec![0u8; stride * h as usize];
        for y in 0..h as usize {
            let kind = raw[y * (stride + 1)];
            for x in 0..stride {
                let v = raw[y * (stride + 1) + 1 + x];
                let a = if x >= 3 { out[y * stride + x - 3] } else { 0 };
                let b = if y > 0 { out[(y - 1) * stride + x] } else { 0 };
                let c = if x >= 3 && y > 0 { out[(y - 1) * stride + x - 3] } else { 0 };
                let p = match kind {
                    0 => 0,
                    1 => a,
                    2 => b,
                    3 => ((u16::from(a) + u16::from(b)) / 2) as u8,
                    4 => paeth(a, b, c),
                    k => panic!("filter {k}"),
                };
                out[y * stride + x] = v.wrapping_add(p);
            }
        }
        (w, h, out)
    }

    #[test]
    fn png_round_trips_every_filter_kind() {
        let (w, h) = (37u32, 23u32);
        let rgb: Vec<u8> = (0..w * h * 3).map(|i| ((i * 7) ^ (i / 13) * 31) as u8).collect();
        let png = encode_png(w, h, &rgb);
        assert_eq!(decode(&png), (w, h, rgb));
        // A smooth gradient picks prediction over none, and compresses.
        let grad: Vec<u8> = (0..256u32 * 64).flat_map(|i| [(i % 256) as u8, (i / 256) as u8, 128]).collect();
        let png = encode_png(256, 64, &grad);
        assert!(png.len() < grad.len() / 4, "{} bytes", png.len());
        assert_eq!(decode(&png).2, grad);
    }

    #[test]
    fn png_says_srgb() {
        let png = encode_png(1, 1, &[1, 2, 3]);
        let kinds: Vec<[u8; 4]> = chunks(&png).into_iter().map(|(k, _)| k).collect();
        assert_eq!(kinds, vec![*b"IHDR", *b"sRGB", *b"IDAT", *b"IEND"]);
    }

    #[test]
    fn halves_round_trip_and_round_to_nearest() {
        for v in [0.0f32, 1.0, -2.5, 0.333_333_34, 65504.0, 6.1e-5, 3.0e-7, 12.5 / 80.0, 10000.0 / 80.0] {
            let h = f32_to_half(v);
            let back = half_to_f32(h);
            assert!((back - v).abs() <= v.abs() * 1e-3 + 6e-8, "{v} -> {h:#06x} -> {back}");
        }
        assert_eq!(f32_to_half(1.0), 0x3c00);
        assert_eq!(f32_to_half(-2.0), 0xc000);
        assert_eq!(f32_to_half(1e6), 0x7c00);
        assert_eq!(f32_to_half(f32::NAN) & 0x7c00, 0x7c00);
        assert_ne!(f32_to_half(f32::NAN) & 0x3ff, 0);
        // 1 + 2^-11 is halfway between 1 and the next half: to even (1).
        assert_eq!(f32_to_half(1.0 + 2f32.powi(-11)), 0x3c00);
        assert_eq!(f32_to_half(1.0 + 3.0 * 2f32.powi(-11)), 0x3c02);
    }

    #[test]
    fn pq_encodes_what_it_decodes() {
        for nits in [0.0f32, 0.01, 1.0, 80.0, 203.0, 1000.0, 4000.0, 10000.0] {
            let back = pq_to_nits(nits_to_pq(nits));
            assert!((back - nits).abs() <= nits * 1e-3 + 1e-3, "{nits} -> {back}");
        }
        assert!((nits_to_pq(10000.0) - 1.0).abs() < 1e-6);
        assert!((nits_to_pq(100.0) - 0.508_078).abs() < 1e-4);
    }

    #[test]
    fn primaries_convert_both_ways() {
        let rgb = [0.3f32, 0.6, 0.9];
        let back = bt2020_to_bt709(bt709_to_bt2020(rgb));
        for (a, b) in rgb.iter().zip(back) {
            assert!((a - b).abs() < 1e-4, "{rgb:?} -> {back:?}");
        }
    }

    #[test]
    fn hdr10_frames_keep_their_codes_in_the_pq_png() {
        let code = |r: u32, g: u32, b: u32| (r | (g << 10) | (b << 20) | (3 << 30)).to_le_bytes();
        let mut rows = Vec::new();
        rows.extend(code(1023, 0, 512));
        rows.extend(code(0, 0, 0));
        let (rgb, levels) = to_pq16(RGB10A2, SPACE_HDR10, 2, 1, 8, &rows).unwrap();
        assert_eq!(rgb, [0xff, 0xff, 0, 0, 0x80, 0x20, 0, 0, 0, 0, 0, 0]);
        assert!((levels.max_cll - 10000.0).abs() < 1.0, "{levels:?}");
        assert!((levels.max_fall - 5000.0).abs() < 1.0, "{levels:?}");
        assert_eq!(to_pq16(RGB10A2, SPACE_SDR, 2, 1, 8, &rows), None);
        assert_eq!(to_pq16(BGRA8, SPACE_HDR10, 2, 1, 8, &rows), None);
        assert_eq!(to_pq16(RGB10A2, SPACE_HDR10, 2, 2, 8, &rows), None);
    }

    #[test]
    fn scrgb_frames_go_to_pq_and_to_half_floats() {
        // scRGB 2.5 = 200 nits of BT.709 white; white stays white in BT.2020.
        let two_and_a_half = f32_to_half(2.5).to_le_bytes();
        let mut rows = Vec::new();
        for _ in 0..3 {
            rows.extend(two_and_a_half);
        }
        rows.extend(f32_to_half(1.0).to_le_bytes());
        let (rgb, levels) = to_pq16(RGBA16F, SPACE_SCRGB, 1, 1, 8, &rows).unwrap();
        let channel = |i: usize| u16::from_be_bytes([rgb[i], rgb[i + 1]]);
        let want = (nits_to_pq(200.0) * 65535.0 + 0.5) as u16;
        for i in [0, 2, 4] {
            assert!(channel(i).abs_diff(want) <= 40, "{} vs {want}", channel(i));
        }
        assert!((levels.max_cll - 200.0).abs() < 1.0, "{levels:?}");
        let half = to_scrgb_half(RGBA16F, SPACE_SCRGB, 1, 1, 8, &rows).unwrap();
        assert_eq!(half, [f32_to_half(2.5), f32_to_half(2.5), f32_to_half(2.5), f32_to_half(1.0)]);
        // HDR10 PQ for 80 nits of BT.2020 white is scRGB 1.0.
        let code = (nits_to_pq(80.0) * 1023.0).round() as u32;
        let v = (code | (code << 10) | (code << 20)).to_le_bytes();
        let half = to_scrgb_half(RGB10A2, SPACE_HDR10, 1, 1, 4, &v).unwrap();
        for c in &half[..3] {
            assert!((half_to_f32(*c) - 1.0).abs() < 0.02, "{}", half_to_f32(*c));
        }
        assert_eq!(to_scrgb_half(BGRA8, SPACE_SDR, 1, 1, 4, &v), None);
    }

    #[test]
    fn pq_png_says_what_it_holds() {
        let rgb16: Vec<u8> = (0..3 * 2 * 6).map(|i| (i * 37) as u8).collect();
        let png = encode_png_pq(3, 2, &rgb16, Levels { max_cll: 1234.5, max_fall: 56.25 });
        let chunks = chunks(&png);
        let kinds: Vec<[u8; 4]> = chunks.iter().map(|(k, _)| *k).collect();
        assert_eq!(kinds, vec![*b"IHDR", *b"cICP", *b"mDCv", *b"cLLi", *b"IDAT", *b"IEND"]);
        assert_eq!(&chunks[0].1[8..], &[16, 2, 0, 0, 0]);
        assert_eq!(chunks[1].1, [9, 16, 0, 1]);
        let mdcv = &chunks[2].1;
        assert_eq!(mdcv.len(), 24);
        assert_eq!(u16::from_be_bytes([mdcv[0], mdcv[1]]), 35400); // red x 0.708
        assert_eq!(u16::from_be_bytes([mdcv[12], mdcv[13]]), 15635); // white x 0.3127
        assert_eq!(u32::from_be_bytes(mdcv[16..20].try_into().unwrap()), 10_000_000);
        assert_eq!(chunks[3].1, [12_345_000u32.to_be_bytes(), 562_500u32.to_be_bytes()].concat());
        // The pixels come back (16-bit, 6 bytes a pixel, filters undone).
        let idat: Vec<u8> = chunks.iter().filter(|(k, _)| k == b"IDAT").flat_map(|(_, d)| d.clone()).collect();
        let stride = 3 * 6;
        let mut raw = vec![0u8; (stride + 1) * 2];
        let (got, rc) = zlib_rs::decompress_slice(&mut raw, &idat, zlib_rs::InflateConfig::default());
        assert_eq!(rc, zlib_rs::ReturnCode::Ok);
        assert_eq!(got.len(), raw.len());
        let mut out = vec![0u8; stride * 2];
        for y in 0..2 {
            let kind = raw[y * (stride + 1)];
            for x in 0..stride {
                let v = raw[y * (stride + 1) + 1 + x];
                let a = if x >= 6 { out[y * stride + x - 6] } else { 0 };
                let b = if y > 0 { out[(y - 1) * stride + x] } else { 0 };
                let c = if x >= 6 && y > 0 { out[(y - 1) * stride + x - 6] } else { 0 };
                let p = match kind {
                    0 => 0,
                    1 => a,
                    2 => b,
                    3 => ((u16::from(a) + u16::from(b)) / 2) as u8,
                    4 => paeth(a, b, c),
                    k => panic!("filter {k}"),
                };
                out[y * stride + x] = v.wrapping_add(p);
            }
        }
        assert_eq!(out, rgb16);
    }

    #[test]
    fn jxr_files_are_jpeg_xr() {
        let half: Vec<u16> = (0..8 * 4 * 4).map(|i| f32_to_half((i % 13) as f32 / 4.0)).collect();
        match encode_jxr(8, 4, &half) {
            Ok(jxr) => assert_eq!(&jxr[..4], b"II\xbc\x01", "{} bytes", jxr.len()),
            // Wine has no JPEG XR encoder; Windows has one.
            Err(error) if error.starts_with("JPEG XR encoder") || error.starts_with("imaging factory") => {
                eprintln!("no JPEG XR encoder here: {error}");
            }
            Err(error) => panic!("{error}"),
        }
        assert_eq!(encode_jxr(8, 4, &half[..8]), Err("short pixels".into()));
    }

    #[test]
    fn sdr_rows_keep_their_bytes_and_drop_padding() {
        // 2x2 BGRA with 4 bytes of row padding.
        let rows = [
            1, 2, 3, 255, 4, 5, 6, 255, 9, 9, 9, 9, //
            7, 8, 9, 255, 10, 11, 12, 255, 9, 9, 9, 9,
        ];
        let bgra = to_srgb8(BGRA8, SPACE_SDR, 2, 2, 12, &rows, 0.0).unwrap();
        assert_eq!(bgra, [3, 2, 1, 6, 5, 4, 9, 8, 7, 12, 11, 10]);
        let rgba = to_srgb8(RGBA8_SRGB, SPACE_SDR, 2, 2, 12, &rows, 0.0).unwrap();
        assert_eq!(rgba, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    }

    #[test]
    fn short_rows_and_unknown_formats_are_refused() {
        assert_eq!(to_srgb8(BGRA8, SPACE_SDR, 2, 2, 8, &[0; 12], 0.0), None);
        assert_eq!(to_srgb8(BGRA8, SPACE_SDR, 2, 1, 4, &[0; 8], 0.0), None);
        assert_eq!(to_srgb8(2, SPACE_SDR, 1, 1, 16, &[0; 16], 0.0), None);
        assert_eq!(to_srgb8(BGRA8, SPACE_SDR, 0, 1, 4, &[0; 4], 0.0), None);
    }

    #[test]
    fn ten_bit_sdr_scales_to_eight_bits() {
        let v: u32 = 1023 | (512 << 10) | (3 << 30);
        assert_eq!(to_srgb8(RGB10A2, SPACE_SDR, 1, 1, 4, &v.to_le_bytes(), 0.0).unwrap(), [255, 128, 0]);
    }

    fn pq_code(nits: f32) -> u32 {
        (crate::hdr::nits_to_pq(nits) * 1023.0).round() as u32
    }

    #[test]
    fn pq_decodes_reference_levels() {
        assert!((pq_to_nits(crate::hdr::nits_to_pq(203.0)) - 203.0).abs() < 0.5);
        assert!((pq_to_nits(1.0) - 10000.0).abs() < 1.0);
        assert_eq!(pq_to_nits(0.0), 0.0);
    }

    #[test]
    fn hdr10_paper_white_grey_is_sdr_white_and_highlights_roll_off() {
        let white = pq_code(200.0);
        let pixel = |r: u32, g: u32, b: u32| (r | (g << 10) | (b << 20)).to_le_bytes();
        let mut rows = Vec::new();
        rows.extend(pixel(white, white, white));
        rows.extend(pixel(pq_code(50.0), pq_code(50.0), pq_code(50.0)));
        rows.extend(pixel(pq_code(1000.0), pq_code(1000.0), pq_code(1000.0)));
        rows.extend(pixel(0, 0, 0));
        let rgb = to_srgb8(RGB10A2, SPACE_HDR10, 4, 1, 16, &rows, 200.0).unwrap();
        // Paper white: just under white after the shoulder (not clipped).
        assert!((235..=255).contains(&rgb[0]), "{rgb:?}");
        assert!(rgb[0] == rgb[1] && rgb[1] == rgb[2]);
        // A quarter of paper white: kept linear, sRGB(0.25) = 137.
        assert!((rgb[3] as i32 - 137).abs() <= 3, "{rgb:?}");
        // Five times paper white: near white, above paper white.
        assert!(rgb[6] >= rgb[0] && rgb[6] >= 250, "{rgb:?}");
        assert_eq!(&rgb[9..], &[0, 0, 0]);
    }

    #[test]
    fn hdr10_keeps_hue_of_pure_bt709_red() {
        // BT.709 red at 100 nits, expressed in BT.2020 then PQ.
        let [r, g, b] = [0.627_4_f32, 0.069_1, 0.016_4].map(|c| pq_code(c * 100.0));
        let rows = (r | (g << 10) | (b << 20)).to_le_bytes();
        let rgb = to_srgb8(RGB10A2, SPACE_HDR10, 1, 1, 4, &rows, 100.0).unwrap();
        assert!(rgb[0] > 200 && rgb[1] < 30 && rgb[2] < 30, "{rgb:?}");
    }

    #[test]
    fn scrgb_maps_80_nit_units() {
        // 2.5 is 0x4100 and 1.0 is 0x3c00 in half precision.
        let mut rows = Vec::new();
        for c in [0x4100u16, 0x4100, 0x4100, 0x3c00] {
            rows.extend(c.to_le_bytes());
        }
        // 2.5 x 80 = 200 nits at a 200-nit paper white: SDR white (rolled off).
        let rgb = to_srgb8(RGBA16F, SPACE_SCRGB, 1, 1, 8, &rows, 200.0).unwrap();
        assert!(rgb[0] >= 235 && rgb[0] == rgb[1] && rgb[1] == rgb[2], "{rgb:?}");
        assert_eq!(half_to_f32(0x3c00), 1.0);
        assert_eq!(half_to_f32(0x4100), 2.5);
        assert_eq!(half_to_f32(0xbc00), -1.0);
    }

    #[test]
    fn curve_is_continuous_monotonic_and_never_above_white() {
        assert_eq!(ToneMap::curve(0.5), 0.5);
        assert!((ToneMap::curve(KNEE + 1e-4) - (KNEE + 1e-4)).abs() < 1e-4);
        let mut last = 0.0;
        for i in 0..1000 {
            let y = ToneMap::curve(i as f32 * 0.05);
            assert!(y >= last && y <= 1.0);
            last = y;
        }
    }

    // One test owns the global ticket state (tests run in parallel).
    #[test]
    fn tickets_are_shared_claimed_once_and_finished() {
        let first = request();
        assert_eq!(request(), first, "a shot not yet taken is shared");
        let taking = claim().expect("asked");
        assert!(claim().is_none(), "taken once");
        // A present that steps aside gives it back.
        drop(taking);
        let mut taking = claim().expect("given back");
        assert_eq!(taking.0, first);
        let rows = [10u8, 20, 30, 255];
        // Finished by hand as the encoder would.
        let ticket = std::mem::take(&mut taking.0);
        drop(taking);
        assert!(claim().is_none(), "a finished claim is not given back");
        let rgb = to_srgb8(RGBA8, SPACE_SDR, 1, 1, 4, &rows, 0.0).unwrap();
        finish(ticket, Ok(Shot { width: 1, height: 1, hdr: false, png: encode_png(1, 1, &rgb), hdr_png: None, jxr: None }));
        let shot = wait(ticket, Duration::from_millis(10)).unwrap();
        assert_eq!(decode(&shot.png).2, [10, 20, 30]);
        // The next ask is a new ticket; unanswered, the wait times out.
        let second = request();
        assert_ne!(second, first);
        assert!(wait(second, Duration::from_millis(20)).unwrap_err().contains("within"));
        cancel(second);
        assert!(claim().is_none(), "cancelled before a present took it");
        assert!(wait(second + 1, Duration::ZERO).is_err());
        // A failed read-back fails the ticket at once.
        let third = request();
        claim().unwrap().taken(None, SPACE_SDR);
        assert!(wait(third, Duration::from_secs(1)).unwrap_err().contains("read back"));
        assert!(on_presenting_thread());
    }
}
