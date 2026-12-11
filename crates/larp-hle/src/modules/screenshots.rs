//! Screenshots a title takes through the capture area (`XAppCapture*`, the
//! object `display` hands out): `XAppCaptureTakeScreenshot` saves the next
//! frame presented (`larp_gpu::screenshot`, full size, an sRGB PNG; HDR
//! frames tone-mapped) to the screenshots folder, as the system's capture
//! does on the console and on Windows, and gives its file name as the local
//! id. `XAppCaptureOpenScreenshotStream`, `...ReadScreenshotStream` and
//! `...CloseScreenshotStream` give the file's bytes back to the title (the
//! title keeps a copy in its own gallery that way).
//!
//! The call answers once the frame is read back and the shot is encoded
//! and saved after it (with `LARP_PHOTO_SUPERSAMPLE`, the frame is first
//! drawn above the output size by the title's own scaling modes); an HDR frame
//! is also saved as it was shown, as `<stem>.jxr` and `<stem>.hdr.png`
//! beside the SDR `<stem>.png` (the title is told of the SDR file only).
//! A note at the top of the picture says when a shot is saved.
//!
//! The folder is `LARP_SCREENSHOT_DIR`, else `Larp\<title>` in the user's
//! Pictures folder.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashSet;
use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, Methods, Object, S_OK, add_ref, missing};

/// `APPCAPTURE_MAX_LOCALID_LENGTH` (`XAppCapture.h`).
pub const MAX_LOCAL_ID: usize = 250;
/// `XAppCaptureScreenshotFormatFlag::SDR`.
pub const FORMAT_SDR: u16 = 1;
/// `XAppCaptureScreenshotFormatFlag::HDR`.
pub const FORMAT_HDR: u16 = 2;
/// `E_FAIL`: the screenshot was not taken.
pub const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND)`: no screenshot of that id.
pub const NOT_FOUND: HRESULT = 0x8007_0002_u32 as i32;
/// How long a shot may take: the next present, its read-back and its PNG.
const TAKING: Duration = Duration::from_secs(10);

/// `XAppCaptureTakeScreenshotResult`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TakeScreenshotResult {
    pub local_id: [u8; MAX_LOCAL_ID],
    pub available_formats: u16,
}

/// Where screenshots go: `LARP_SCREENSHOT_DIR`, else `Larp\<title>` in the
/// user's Pictures folder (the profile's `Pictures` if Windows does not
/// say).
pub fn folder() -> PathBuf {
    if let Some(dir) = std::env::var_os("LARP_SCREENSHOT_DIR").filter(|d| !d.is_empty()) {
        return PathBuf::from(dir);
    }
    let pictures = known_pictures()
        .or_else(|| std::env::var_os("USERPROFILE").map(|home| PathBuf::from(home).join("Pictures")))
        .unwrap_or_else(|| PathBuf::from("screenshots"));
    let title = crate::runtime::title();
    pictures.join("Larp").join(folder_name(&title.name, title.id))
}

fn known_pictures() -> Option<PathBuf> {
    use windows::Win32::System::Com::CoTaskMemFree;
    use windows::Win32::UI::Shell::{FOLDERID_Pictures, KNOWN_FOLDER_FLAG, SHGetKnownFolderPath};
    // SAFETY: a known folder id; the returned string is freed below.
    unsafe {
        let path = SHGetKnownFolderPath(&FOLDERID_Pictures, KNOWN_FOLDER_FLAG(0), None).ok()?;
        let text = path.to_string().ok();
        CoTaskMemFree(Some(path.0 as *const c_void));
        text.map(PathBuf::from)
    }
}

/// The title's folder: its display name with what Windows forbids in a
/// file name left out, else its title id, else `Title`.
pub fn folder_name(name: &str, id: u32) -> String {
    let clean: String = name
        .chars()
        .filter(|c| !c.is_control() && !matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*'))
        .collect();
    let clean = clean.trim().trim_end_matches('.').trim();
    if !clean.is_empty() {
        clean.to_owned()
    } else if id != 0 {
        format!("{id:08X}")
    } else {
        "Title".to_owned()
    }
}

/// A local id is a file name of ours in the folder: `<stem>.png`, no path.
pub fn valid_local_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() < MAX_LOCAL_ID
        && id.ends_with(".png")
        && !id.starts_with('.')
        && !id.contains(['/', '\\', ':'])
        && !id.contains("..")
}

/// `Screenshot <date> <time>.png` in local time, `(2)`, `(3)`... after it
/// if the folder has the name already or a shot not yet saved holds it.
fn new_local_id(folder: &Path) -> String {
    new_local_id_skipping(folder, &[])
}

/// [`new_local_id`], also passing over the ids in `taken`.
fn new_local_id_skipping(folder: &Path, taken: &[String]) -> String {
    // SAFETY: plain query into a local.
    let t = unsafe {
        let mut t = std::mem::zeroed();
        windows_sys::Win32::System::SystemInformation::GetLocalTime(&mut t);
        t
    };
    let stem = format!(
        "Screenshot {:04}-{:02}-{:02} {:02}-{:02}-{:02}",
        t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond
    );
    unique_local_id(folder, &stem, taken)
}

fn unique_local_id(folder: &Path, stem: &str, taken: &[String]) -> String {
    let mut id = format!("{stem}.png");
    let mut n = 2;
    while folder.join(&id).exists() || taken.contains(&id) {
        id = format!("{stem} ({n}).png");
        n += 1;
    }
    id
}

/// Writes `png` as `id` in `folder` (whole or not at all: a partial file
/// is renamed into place once written).
pub fn save(folder: &Path, id: &str, png: &[u8]) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(folder)?;
    let path = folder.join(id);
    let part = folder.join(format!("{id}.part"));
    std::fs::write(&part, png)?;
    std::fs::rename(&part, &path).inspect_err(|_| {
        let _ = std::fs::remove_file(&part);
    })?;
    Ok(path)
}

/// Saves `shot` as `id` in `folder`, and an HDR shot's two HDR files beside
/// it (`<stem>.jxr`, `<stem>.hdr.png`) before it, each whole or not at all;
/// the path of the SDR file. An HDR file that cannot be written is logged
/// and left out.
pub fn save_shot(folder: &Path, id: &str, shot: &larp_gpu::screenshot::Shot) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(folder)?;
    let stem = id.strip_suffix(".png").unwrap_or(id);
    for (name, bytes) in [(format!("{stem}.jxr"), &shot.jxr), (format!("{stem}.hdr.png"), &shot.hdr_png)] {
        if let Some(bytes) = bytes
            && let Err(error) = save(folder, &name, bytes)
        {
            tracing::warn!(%error, path = %folder.join(&name).display(), "screenshot: HDR file not saved");
        }
    }
    save(folder, id, &shot.png)
}

/// The note shown at the top once `shot` is saved as `id`.
pub fn saved_note(id: &str, shot: &larp_gpu::screenshot::Shot) -> String {
    let hdr = shot.jxr.is_some() || shot.hdr_png.is_some();
    larp_core::i18n::format(if hdr { "screenshot.saved_hdr" } else { "screenshot.saved" }, &[&id])
}

/// Takes a shot with `take` (blocking), saves it in `folder` and fills
/// `result`: the success the title expects, or the error it shows.
pub fn take_into(
    take: impl FnOnce() -> Result<Arc<larp_gpu::screenshot::Shot>, String>,
    folder: &Path,
    result: &mut TakeScreenshotResult,
) -> HRESULT {
    let shot = match take() {
        Ok(shot) => shot,
        Err(error) => {
            tracing::warn!(%error, "screenshot: not taken");
            return E_FAIL;
        }
    };
    if let Err(error) = std::fs::create_dir_all(folder) {
        tracing::warn!(%error, folder = %folder.display(), "screenshot: no folder for it");
        return E_FAIL;
    }
    let id = new_local_id(folder);
    match save_shot(folder, &id, &shot) {
        Ok(path) => {
            tracing::info!(
                path = %path.display(),
                width = shot.width,
                height = shot.height,
                hdr = shot.hdr,
                bytes = shot.png.len(),
                hdr_files = shot.jxr.is_some() as u8 + shot.hdr_png.is_some() as u8,
                "screenshot: saved"
            );
            write_result(result, &id);
            S_OK
        }
        Err(error) => {
            tracing::warn!(%error, path = %folder.join(&id).display(), "screenshot: not saved");
            E_FAIL
        }
    }
}

fn write_result(result: &mut TakeScreenshotResult, id: &str) {
    result.local_id = [0; MAX_LOCAL_ID];
    result.local_id[..id.len()].copy_from_slice(id.as_bytes());
    // One file, SDR (HDR frames are tone-mapped into it).
    result.available_formats = FORMAT_SDR;
}

/// `LARP_PHOTO_SUPERSAMPLE`: render a photo's frame above the output size
/// with the title's own scaling modes 11 to 15 (`5/4`, `3/2`, `7/4`, `2`,
/// `5/2`), resolved to the output by its own temporal upscaler; off when
/// unset. The mode for a value, and the ratio it names.
pub fn supersample_mode(value: Option<&str>) -> Option<(i32, &'static str)> {
    let v = value?.trim().trim_end_matches(['x', 'X']).replace(' ', "");
    [(11, "5/4"), (12, "3/2"), (13, "7/4"), (14, "2"), (15, "5/2")]
        .into_iter()
        .find(|(_, ratio)| *ratio == v || (*ratio == "2" && (v == "2/1" || v == "2.0")) || (*ratio == "3/2" && v == "1.5"))
}

/// The ratio for the next shot: `supersample.txt` in the screenshots folder
/// when it is there (its text as `LARP_PHOTO_SUPERSAMPLE`'s; `off` for none,
/// so a session can switch without a restart), else `LARP_PHOTO_SUPERSAMPLE`.
fn supersample(folder: &Path) -> Option<(i32, &'static str)> {
    let text = std::fs::read_to_string(folder.join("supersample.txt")).ok();
    let mode = match text {
        Some(text) => supersample_mode(Some(&text)),
        None => supersample_mode(larp_core::switch::var("LARP_PHOTO_SUPERSAMPLE").ok().as_deref()),
    };
    if let Some((mode, ratio)) = mode {
        tracing::info!(mode, ratio, "photo: this shot is supersampled");
    }
    mode
}

/// Frames the title draws at a photo's render size before its shot: its
/// temporal upscaler gathers them (the world stands still in Photo Mode).
const SETTLE_FRAMES: u64 = 30;

fn wait_until(timeout: Duration, done: impl Fn() -> bool) -> bool {
    let until = Instant::now() + timeout;
    while !done() {
        if Instant::now() >= until {
            return false;
        }
        std::thread::sleep(Duration::from_millis(4));
    }
    true
}

/// A photo's frame at `mode`: the title's scaling mode and its own upscaler
/// asked for, its frame reset waited for (it makes every render-size
/// target again), then [`SETTLE_FRAMES`] frames. Blocks the calling thread
/// (not the one that presents) for that long.
fn supersample_begin(mode: i32, ratio: &str) {
    let started = Instant::now();
    let resets = larp_gpu::dlss::frame_resets();
    let given = crate::settings::photo_scalings_given();
    crate::settings::photo_scaling(Some(mode));
    let taken = wait_until(Duration::from_secs(2), || crate::settings::photo_scalings_given() != given);
    larp_gpu::dlss::photo_own(true);
    let reset = taken && wait_until(Duration::from_secs(5), || larp_gpu::dlss::frame_resets() != resets);
    let from = larp_gpu::frame::current();
    let settled = wait_until(Duration::from_secs(5), || larp_gpu::frame::current() >= from + SETTLE_FRAMES);
    tracing::info!(
        mode,
        ratio,
        taken,
        reset,
        settled,
        frames = larp_gpu::frame::current() - from,
        ms = started.elapsed().as_millis() as u64,
        "photo: supersampled frame asked for"
    );
}

/// The title's scaling mode and upscaler given back after a supersampled
/// photo; the title takes them at its next frame reset.
fn supersample_end() {
    crate::settings::photo_scaling(None);
    larp_gpu::dlss::photo_own(false);
    tracing::info!("photo: scaling mode and upscaler given back");
}

/// `XAppCaptureTakeScreenshot(user, result)`. Answers once the next frame
/// presented has been read back, with the id the shot will have; it is
/// encoded and saved after the call returns, and a stream opened on the id
/// waits for the file. Called on the thread that presents (where a wait
/// would be for a present that cannot come) it answers at once. With
/// `LARP_PHOTO_SUPERSAMPLE` the frame is first drawn above the output size
/// ([`supersample_begin`]). A note at the top says when it is saved.
extern "system" fn take_screenshot(_: *const Object, _user: *const c_void, result: *mut TakeScreenshotResult) -> HRESULT {
    // SAFETY: the title passes room for the result, or null.
    let Some(result) = (unsafe { result.as_mut() }) else {
        return E_INVALIDARG;
    };
    let folder = folder();
    if let Err(error) = std::fs::create_dir_all(&folder) {
        tracing::warn!(%error, folder = %folder.display(), "screenshot: no folder for it");
        return E_FAIL;
    }
    let presenting = larp_gpu::screenshot::on_presenting_thread();
    let supersampled = if presenting { None } else { supersample(&folder) };
    if let Some((mode, ratio)) = supersampled {
        supersample_begin(mode, ratio);
    }
    let ticket = larp_gpu::screenshot::request();
    // Chosen and held under one lock: a second shot asked for before the
    // first is saved gets a name of its own.
    let id = {
        let mut saving = saving();
        let id = new_local_id_skipping(&folder, &saving);
        saving.push(id.clone());
        id
    };
    if !presenting {
        let read = larp_gpu::screenshot::wait_read(ticket, TAKING);
        if supersampled.is_some() {
            supersample_end();
        }
        if !read {
            tracing::warn!("screenshot: no frame was read back in time");
            larp_gpu::screenshot::cancel(ticket);
            saving().retain(|saving| *saving != id);
            return E_FAIL;
        }
    }
    write_result(result, &id);
    let later = {
        let id = id.clone();
        move || {
            let shot = larp_gpu::screenshot::wait(ticket, TAKING);
            if shot.is_err() {
                larp_gpu::screenshot::cancel(ticket);
            }
            let saved = shot.and_then(|shot| save_shot(&folder, &id, &shot).map(|path| (path, shot)).map_err(|e| e.to_string()));
            let saved = match saved {
                Ok((path, shot)) => {
                    tracing::info!(
                        path = %path.display(),
                        width = shot.width,
                        height = shot.height,
                        hdr = shot.hdr,
                        supersampled = supersampled.map_or("", |(_, ratio)| ratio),
                        bytes = shot.png.len(),
                        hdr_files = shot.jxr.is_some() as u8 + shot.hdr_png.is_some() as u8,
                        "screenshot: saved"
                    );
                    if larp_gpu::screenshot::extras() {
                        larp_gpu::screenshot::toast(&saved_note(&id, &shot));
                    }
                    true
                }
                Err(error) => {
                    tracing::warn!(%error, "screenshot: not taken");
                    false
                }
            };
            saving().retain(|saving| *saving != id);
            saved
        }
    };
    if !presenting && !larp_gpu::screenshot::extras() {
        // As before the extras: the take answers once the file is saved.
        return if later() { S_OK } else { E_FAIL };
    }
    match std::thread::Builder::new().name("screenshot save".into()).spawn(later) {
        Ok(_) => S_OK,
        Err(error) => {
            tracing::warn!(%error, "screenshot: no thread to save it");
            saving().retain(|saving| *saving != id);
            larp_gpu::screenshot::cancel(ticket);
            E_FAIL
        }
    }
}

/// The bytes of screenshot `id` in `folder`, waiting up to `timeout` for
/// one still being saved.
pub fn read_shot(folder: &Path, id: &str, timeout: Duration) -> Result<Vec<u8>, HRESULT> {
    if !valid_local_id(id) {
        return Err(E_INVALIDARG);
    }
    let path = folder.join(id);
    let until = Instant::now() + timeout;
    loop {
        match std::fs::read(&path) {
            Ok(bytes) => return Ok(bytes),
            Err(_) if Instant::now() < until && (saving().iter().any(|s| s == id) || folder.join(format!("{id}.part")).exists()) => {}
            Err(error) => {
                tracing::warn!(%error, path = %path.display(), "screenshot: stream not opened");
                return Err(NOT_FOUND);
            }
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Ids of shots asked for on the presenting thread, not yet saved.
static SAVING: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn saving() -> std::sync::MutexGuard<'static, Vec<String>> {
    SAVING.lock().unwrap_or_else(|e| e.into_inner())
}

/// Open streams: the boxed bytes each handle points at.
static STREAMS: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

fn streams() -> std::sync::MutexGuard<'static, Option<HashSet<usize>>> {
    STREAMS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A stream over `bytes`; its handle.
pub fn open_bytes(bytes: Vec<u8>) -> *mut c_void {
    let handle = Box::into_raw(Box::new(bytes)) as *mut c_void;
    streams().get_or_insert_with(HashSet::new).insert(handle as usize);
    handle
}

fn with_stream<R>(handle: *mut c_void, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
    let open = streams();
    if !open.as_ref().is_some_and(|s| s.contains(&(handle as usize))) {
        return None;
    }
    // SAFETY: a handle of ours still open (checked under the lock, which
    // a close takes too).
    Some(f(unsafe { &*(handle as *const Vec<u8>) }))
}

/// `XAppCaptureOpenScreenshotStream(localId, format, handle, totalBytes)`.
extern "system" fn open_stream(
    _: *const Object,
    local_id: *const c_char,
    format: u32,
    handle: *mut *mut c_void,
    total: *mut u64,
) -> HRESULT {
    if local_id.is_null() || handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes the NUL-terminated id it was given.
    let id = unsafe { CStr::from_ptr(local_id) }.to_string_lossy().into_owned();
    open_stream_in(&folder(), &id, format as u16, handle, total, TAKING)
}

/// [`open_stream`] in `folder`.
pub fn open_stream_in(
    folder: &Path,
    id: &str,
    format: u16,
    handle: *mut *mut c_void,
    total: *mut u64,
    timeout: Duration,
) -> HRESULT {
    if handle.is_null() {
        return E_INVALIDARG;
    }
    if format != FORMAT_SDR {
        // Only the SDR file is made (`availableScreenshotFormats`).
        tracing::warn!(format, %id, "screenshot: a stream of a format not taken");
        return if format & FORMAT_HDR != 0 { NOT_FOUND } else { E_INVALIDARG };
    }
    let bytes = match read_shot(folder, id, timeout) {
        Ok(bytes) => bytes,
        Err(hr) => return hr,
    };
    let len = bytes.len() as u64;
    // SAFETY: checked non-null; the title passes room for a handle and,
    // optionally, a count.
    unsafe {
        handle.write(open_bytes(bytes));
        if !total.is_null() {
            total.write(len);
        }
    }
    tracing::debug!(%id, bytes = len, "screenshot: stream opened");
    S_OK
}

/// `XAppCaptureReadScreenshotStream(handle, start, bytesToRead, buffer,
/// bytesWritten)`.
pub extern "system" fn read_stream(
    _: *const Object,
    handle: *mut c_void,
    start: u64,
    count: u32,
    buffer: *mut u8,
    written: *mut u32,
) -> HRESULT {
    if written.is_null() || (buffer.is_null() && count != 0) {
        return E_INVALIDARG;
    }
    let done = with_stream(handle, |bytes| {
        let Ok(start) = usize::try_from(start) else { return Err(E_INVALIDARG) };
        if start > bytes.len() {
            return Err(E_INVALIDARG);
        }
        let n = (bytes.len() - start).min(count as usize);
        // SAFETY: the title's buffer holds `count` bytes; `n` is no more.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes[start..].as_ptr(), buffer, n);
            written.write(n as u32);
        }
        Ok(())
    });
    match done {
        Some(Ok(())) => S_OK,
        Some(Err(hr)) => hr,
        None => E_INVALIDARG,
    }
}

/// `XAppCaptureCloseScreenshotStream(handle)`.
pub extern "system" fn close_stream(_: *const Object, handle: *mut c_void) -> HRESULT {
    let mut open = streams();
    if !open.as_mut().is_some_and(|s| s.remove(&(handle as usize))) {
        return E_INVALIDARG;
    }
    // SAFETY: a handle of ours, now forgotten by the set.
    drop(unsafe { Box::from_raw(handle as *mut Vec<u8>) });
    S_OK
}

/// `IXAppCaptureImpl4` (`22e672d7-...`): `IXAppCaptureImpl`'s eight methods,
/// `...Impl2`'s four, `...Impl3`'s two and `...Impl4`'s one, by slot.
pub static CAPTURE_VTABLE: Methods<18> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),    // 0x18 XAppCaptureTakeDiagnosticScreenshot
    missing::<4> as *const (),    // 0x20 XAppCaptureRecordDiagnosticClip
    take_screenshot as *const (), // 0x28 XAppCaptureTakeScreenshot
    open_stream as *const (),     // 0x30 XAppCaptureOpenScreenshotStream
    read_stream as *const (),     // 0x38 XAppCaptureReadScreenshotStream
    close_stream as *const (),    // 0x40 XAppCaptureCloseScreenshotStream
    missing::<9> as *const (),    // 0x48 XAppCaptureEnableRecord
    missing::<10> as *const (),   // 0x50 XAppCaptureDisableRecord
    missing::<11> as *const (),   // 0x58 XAppCaptureGetVideoCaptureSettings
    missing::<12> as *const (),   // 0x60 XAppCaptureRecordTimespan
    missing::<13> as *const (),   // 0x68 XAppCaptureReadLocalStream
    missing::<14> as *const (),   // 0x70 XAppCaptureCloseLocalStream
    missing::<15> as *const (),   // 0x78 XAppCaptureStartUserRecord
    missing::<16> as *const (),   // 0x80 XAppCaptureStopUserRecord
    missing::<17> as *const (),   // 0x88 XAppCaptureCancelUserRecord
]);

#[cfg(test)]
mod tests {
    use super::*;
    use larp_gpu::screenshot::{Shot, encode_png};

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("larp-screenshots-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn shot() -> Arc<Shot> {
        let rgb: Vec<u8> = (0..4 * 3 * 3).map(|i| i as u8 * 7).collect();
        Arc::new(Shot { width: 4, height: 3, hdr: false, png: encode_png(4, 3, &rgb), hdr_png: None, jxr: None })
    }

    fn empty() -> TakeScreenshotResult {
        TakeScreenshotResult { local_id: [0xcc; MAX_LOCAL_ID], available_formats: 0xcccc }
    }

    fn id_of(result: &TakeScreenshotResult) -> String {
        let end = result.local_id.iter().position(|&b| b == 0).expect("NUL-terminated");
        String::from_utf8(result.local_id[..end].to_vec()).unwrap()
    }

    #[test]
    fn result_layout_matches_the_gdk_header() {
        // char localId[250]; XAppCaptureScreenshotFormatFlag (uint16_t).
        assert_eq!(size_of::<TakeScreenshotResult>(), 252);
        assert_eq!(std::mem::offset_of!(TakeScreenshotResult, available_formats), 250);
        assert_eq!(align_of::<TakeScreenshotResult>(), 2);
    }

    #[test]
    fn take_saves_the_png_and_succeeds_with_its_id() {
        let folder = temp("take");
        let mut result = empty();
        let taken = shot();
        assert_eq!(take_into(|| Ok(taken.clone()), &folder, &mut result), S_OK);
        assert_eq!(result.available_formats, FORMAT_SDR);
        let id = id_of(&result);
        assert!(valid_local_id(&id), "{id}");
        assert!(id.starts_with("Screenshot ") && id.ends_with(".png"), "{id}");
        assert_eq!(std::fs::read(folder.join(&id)).unwrap(), taken.png);
        assert!(!folder.join(format!("{id}.part")).exists());
        // A second shot in the same second gets a name of its own.
        let mut again = empty();
        assert_eq!(take_into(|| Ok(taken.clone()), &folder, &mut again), S_OK);
        assert_ne!(id_of(&again), id);
        assert!(folder.join(id_of(&again)).exists());
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn an_hdr_shot_saves_its_hdr_files_beside_the_png() {
        let folder = temp("hdr");
        let mut hdr = (*shot()).clone();
        hdr.hdr = true;
        hdr.jxr = Some(b"II\xbc\x01jxr".to_vec());
        hdr.hdr_png = Some(b"pq png".to_vec());
        let path = save_shot(&folder, "Screenshot 1.png", &hdr).unwrap();
        assert_eq!(path, folder.join("Screenshot 1.png"));
        assert_eq!(std::fs::read(&path).unwrap(), hdr.png);
        assert_eq!(std::fs::read(folder.join("Screenshot 1.jxr")).unwrap(), b"II\xbc\x01jxr");
        assert_eq!(std::fs::read(folder.join("Screenshot 1.hdr.png")).unwrap(), b"pq png");
        assert!(saved_note("Screenshot 1.png", &hdr).contains("Screenshot 1.png"));
        let sdr = shot();
        save_shot(&folder, "Screenshot 2.png", &sdr).unwrap();
        assert!(!folder.join("Screenshot 2.jxr").exists() && !folder.join("Screenshot 2.hdr.png").exists());
        assert_ne!(saved_note("Screenshot 2.png", &sdr), saved_note("Screenshot 2.png", &hdr));
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn a_shot_not_taken_fails_and_saves_nothing() {
        let folder = temp("fail");
        let mut result = empty();
        assert_eq!(take_into(|| Err("no present".into()), &folder, &mut result), E_FAIL);
        assert_eq!(result.available_formats, 0xcccc, "result untouched");
        assert!(!folder.exists() || std::fs::read_dir(&folder).unwrap().next().is_none());
    }

    #[test]
    fn the_title_reads_its_shot_back_through_a_stream() {
        let folder = temp("stream");
        let mut result = empty();
        let taken = shot();
        assert_eq!(take_into(|| Ok(taken.clone()), &folder, &mut result), S_OK);
        let id = id_of(&result);
        let mut handle = std::ptr::null_mut();
        let mut total = 0u64;
        assert_eq!(open_stream_in(&folder, &id, FORMAT_SDR, &mut handle, &mut total, Duration::ZERO), S_OK);
        assert_eq!(total, taken.png.len() as u64);
        // Read in small pieces, as the GDK sample does.
        let mut read = Vec::new();
        let mut buffer = [0u8; 7];
        while (read.len() as u64) < total {
            let mut n = 0u32;
            let hr = read_stream(std::ptr::null(), handle, read.len() as u64, buffer.len() as u32, buffer.as_mut_ptr(), &mut n);
            assert_eq!(hr, S_OK);
            assert!(n > 0);
            read.extend_from_slice(&buffer[..n as usize]);
        }
        assert_eq!(read, taken.png);
        // At the end: nothing more; past it: an error.
        let mut n = 99u32;
        assert_eq!(read_stream(std::ptr::null(), handle, total, 7, buffer.as_mut_ptr(), &mut n), S_OK);
        assert_eq!(n, 0);
        assert_eq!(read_stream(std::ptr::null(), handle, total + 1, 7, buffer.as_mut_ptr(), &mut n), E_INVALIDARG);
        assert_eq!(close_stream(std::ptr::null(), handle), S_OK);
        // Closed: neither read nor closed again.
        assert_eq!(read_stream(std::ptr::null(), handle, 0, 7, buffer.as_mut_ptr(), &mut n), E_INVALIDARG);
        assert_eq!(close_stream(std::ptr::null(), handle), E_INVALIDARG);
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn streams_refuse_bad_ids_hdr_and_missing_files() {
        let folder = temp("refuse");
        let mut handle = std::ptr::null_mut();
        let mut total = 0;
        for id in ["", "../secret.png", "a\\b.png", "C:x.png", "shot.jpg", ".png"] {
            assert_eq!(open_stream_in(&folder, id, FORMAT_SDR, &mut handle, &mut total, Duration::ZERO), E_INVALIDARG, "{id}");
        }
        assert_eq!(open_stream_in(&folder, "none.png", FORMAT_SDR, &mut handle, &mut total, Duration::ZERO), NOT_FOUND);
        assert_eq!(open_stream_in(&folder, "none.png", FORMAT_HDR, &mut handle, &mut total, Duration::ZERO), NOT_FOUND);
        assert!(handle.is_null());
    }

    #[test]
    fn folder_names_are_clean() {
        assert_eq!(folder_name("Grand Theft Auto VI", 1), "Grand Theft Auto VI");
        assert_eq!(folder_name("A: B/C?*.", 1), "A BC");
        assert_eq!(folder_name("", 0x1234), "00001234");
        assert_eq!(folder_name("  ", 0), "Title");
    }

    #[test]
    fn supersample_ratios_name_the_titles_modes() {
        assert_eq!(supersample_mode(None), None);
        assert_eq!(supersample_mode(Some("")), None);
        assert_eq!(supersample_mode(Some("off")), None);
        assert_eq!(supersample_mode(Some("5/4")), Some((11, "5/4")));
        assert_eq!(supersample_mode(Some("1.5")), Some((12, "3/2")));
        assert_eq!(supersample_mode(Some("2x")), Some((14, "2")));
        assert_eq!(supersample_mode(Some(" 2/1 ")), Some((14, "2")));
        assert_eq!(supersample_mode(Some("5/2")), Some((15, "5/2")));
        assert_eq!(supersample_mode(Some("3")), None);
    }

    #[test]
    fn unique_ids_count_up() {
        let folder = temp("unique");
        std::fs::create_dir_all(&folder).unwrap();
        assert_eq!(unique_local_id(&folder, "S", &[]), "S.png");
        std::fs::write(folder.join("S.png"), b"x").unwrap();
        std::fs::write(folder.join("S (2).png"), b"x").unwrap();
        assert_eq!(unique_local_id(&folder, "S", &[]), "S (3).png");
        // A shot not saved yet holds its name too.
        assert_eq!(unique_local_id(&folder, "S", &["S (3).png".to_owned()]), "S (4).png");
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn the_vtable_reaches_every_capture_method() {
        // Slot 0x88 (XAppCaptureCancelUserRecord) is the last of Impl4.
        assert_eq!(CAPTURE_VTABLE.0.len() * 8, 0x90);
        assert_eq!(CAPTURE_VTABLE.0[5], take_screenshot as *const ());
        assert_eq!(CAPTURE_VTABLE.0[6], open_stream as *const ());
        assert_eq!(CAPTURE_VTABLE.0[7], read_stream as *const ());
        assert_eq!(CAPTURE_VTABLE.0[8], close_stream as *const ());
    }
}
