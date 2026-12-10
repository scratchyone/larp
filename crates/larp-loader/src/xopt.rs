//! `LARP_XOPT=<profile>`: lays the title's hot functions out together, in
//! the order a sampled profile gives (`larp-xopt`), in memory, after every
//! hook is in and before any title code runs.
//!
//! Each moved function is copied whole into a block of ours beside the
//! image; its old entry becomes a jump to the copy, and direct calls to it
//! go straight to the copy. The copies' unwind data is the original's,
//! registered with `RtlAddFunctionTable`. Functions the layer changed (hooks
//! and patches put in before this) stay where they are. Before anything is
//! written, the result is proven equivalent function by function
//! (`larp_xopt::validate`); if any proof fails nothing is changed.

use std::collections::HashSet;
use std::ffi::c_void;

use anyhow::{Context, Result, bail};
use larp_xopt::{analyze, layout, pe::Pe, rewrite, validate};
use windows_sys::Win32::System::Diagnostics::Debug::{FlushInstructionCache, ReadProcessMemory, RtlAddFunctionTable};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualAlloc, VirtualProtect,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use crate::LoadedImage;

/// The moved code, for crash reports: (region start, region end, image base,
/// (new RVA, old RVA, length) sorted by new RVA).
static MOVED: std::sync::OnceLock<(usize, usize, usize, Vec<(u32, u32, u32)>)> = std::sync::OnceLock::new();

/// `module+rva (moved)` for an address in the moved code, naming where the
/// instruction was in the image before the move.
pub(crate) fn locate_moved(address: usize) -> Option<String> {
    let (lo, hi, base, rows) = MOVED.get()?;
    if address < *lo || address >= *hi {
        return None;
    }
    let r = (address - base) as u32;
    let k = rows.partition_point(|row| row.0 <= r).checked_sub(1)?;
    let (n, o, len) = rows[k];
    (r < n + len).then(|| format!("title+{:#x} (moved by xopt to +{r:#x})", o + (r - n)))
}

/// What was done.
pub struct Laid {
    pub moved: usize,
    pub moved_bytes: u64,
    pub sampled_share: f64,
    pub pinned_by_layer: usize,
    pub proven_pairs: usize,
    pub region: usize,
}

fn snapshot(base: usize, size: usize) -> Vec<u8> {
    let mut out = vec![0u8; size];
    let chunk = 1 << 20;
    let mut at = 0;
    while at < size {
        let n = chunk.min(size - at);
        let mut read = 0usize;
        // SAFETY: reads our own process through the kernel into our buffer; fails cleanly.
        let ok = unsafe {
            ReadProcessMemory(GetCurrentProcess(), (base + at) as *const c_void, out[at..].as_mut_ptr().cast(), n, &mut read)
        } != 0;
        if !ok {
            // Page by page: what cannot be read stays zero.
            for p in (0..n).step_by(4096) {
                let m = 4096.min(n - p);
                // SAFETY: as above.
                unsafe {
                    ReadProcessMemory(
                        GetCurrentProcess(),
                        (base + at + p) as *const c_void,
                        out[at + p..].as_mut_ptr().cast(),
                        m,
                        &mut read,
                    )
                };
            }
        }
        at += n;
    }
    out
}

/// A block of `len` bytes above the image, as close as it can be had.
fn region_above(base: usize, size: usize, len: usize) -> Option<usize> {
    let gran = 1 << 16;
    let start = (base + size).div_ceil(gran) * gran;
    let mut hint = start;
    while hint + len < base + (1 << 30) {
        // SAFETY: asks for fresh memory at a hint; null when taken.
        let p = unsafe { VirtualAlloc(hint as *const c_void, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        if !p.is_null() {
            return Some(p as usize);
        }
        hint += gran * 16;
    }
    None
}

/// # Safety
/// No title code may run yet, and nothing else may be writing the image.
pub unsafe fn optimise_layout(image: &LoadedImage, profile: &str) -> Result<Laid> {
    let base = image.base();
    // The file the image was mapped from (`load` wrote it).
    let file = Pe::parse(std::fs::read(image.file()).context("reading the mapped image's file")?).context("the mapped image's file")?;
    let size = file.size_of_image as usize;
    let old = Pe::from_memory(snapshot(base, size), base as u64)?;
    // Functions the layer has changed since the file was mapped.
    let mut pins = HashSet::new();
    for rf in file.pdata() {
        let len = rf.end.saturating_sub(rf.begin);
        if let (Some(a), Some(b)) = (file.bytes(rf.begin, len), old.bytes(rf.begin, len))
            && a != b
        {
            pins.insert(rf.begin);
        }
    }
    let prof = layout::Profile::read(profile)?;
    let split = std::env::var("LARP_XOPT_SPLIT").map_or(true, |v| v.trim() != "0");
    // Plan, prove; a function whose own proof fails stays where it is, and the rest is planned
    // and proven again (at most a few rounds; any other failure leaves everything as it was).
    let mut dropped = 0;
    let (l, len, region, report) = loop {
        let an = analyze::analyze(&old, &pins)?;
        let plan = rewrite::Plan { order: layout::order(&an, &prof), split, heat: prof.heat.clone() };
        let probe = rewrite::plan_layout(&old, &an, &plan, (size.div_ceil(1 << 16) << 16) as u32)?;
        let len = probe.text.len() + 4096;
        let region = region_above(base, size, len).context("no free block within reach above the image")?;
        let text_rva = (region - base) as u32;
        let l = rewrite::plan_layout(&old, &an, &plan, text_rva)?;
        let mut new = old.with_code_at(text_rva, &l.text);
        for (rva, b) in &l.patches {
            new.bytes_mut(*rva, b.len() as u32).context("patch outside the image")?.copy_from_slice(b);
        }
        let report = validate::validate_with(&old, &new, Some(&l.new_entries))?;
        drop(new);
        if report.failures.is_empty() {
            break (l, len, region, report);
        }
        // SAFETY: our own block, unused.
        unsafe { windows_sys::Win32::System::Memory::VirtualFree(region as *mut c_void, 0, windows_sys::Win32::System::Memory::MEM_RELEASE) };
        for f in report.failures.iter().take(10) {
            tracing::warn!("xopt: proof failed: {f}");
        }
        let only_functions = report.failed_functions.len() == report.failures.len();
        if !only_functions || report.failed_functions.is_empty() || dropped >= 3 {
            bail!("{} proofs failed; the layout is left as it was", report.failures.len());
        }
        dropped += 1;
        pins.extend(report.failed_functions.iter().copied());
    };
    if report.moved != l.moved.len() {
        bail!("the proof saw {} moved functions, the plan {}", report.moved, l.moved.len());
    }
    // Write: the new code, then the jumps and retargeted calls, then the table.
    // SAFETY: our fresh block, `len` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(l.text.as_ptr(), region as *mut u8, l.text.len());
        let mut was = 0u32;
        if VirtualProtect(region as *const c_void, len, PAGE_EXECUTE_READ, &mut was) == 0 {
            bail!("protecting the new code: {}", std::io::Error::last_os_error());
        }
    }
    for (rva, b) in &l.patches {
        let at = base + *rva as usize;
        let mut was = 0u32;
        // SAFETY: inside the mapped image; no title thread runs; protection restored after.
        unsafe {
            if VirtualProtect(at as *const c_void, b.len(), PAGE_EXECUTE_READWRITE, &mut was) == 0 {
                bail!("unprotecting {at:#x}: {}", std::io::Error::last_os_error());
            }
            std::ptr::copy_nonoverlapping(b.as_ptr(), at as *mut u8, b.len());
            let mut tmp = 0u32;
            VirtualProtect(at as *const c_void, b.len(), was, &mut tmp);
        }
    }
    let mut entries: Vec<[u32; 3]> = l.new_entries.iter().map(|rf| [rf.begin, rf.end, rf.unwind]).collect();
    entries.sort_unstable();
    let entries: &'static [[u32; 3]] = Box::leak(entries.into_boxed_slice());
    // SAFETY: RUNTIME_FUNCTION is three u32s; the table lives for the process; RVAs are relative to `base`.
    let ok = unsafe { RtlAddFunctionTable(entries.as_ptr().cast(), entries.len() as u32, base as u64) };
    // SAFETY: flushes our own process's code.
    unsafe {
        FlushInstructionCache(GetCurrentProcess(), base as *const c_void, size);
        FlushInstructionCache(GetCurrentProcess(), region as *const c_void, len);
    }
    if !ok {
        tracing::warn!("xopt: RtlAddFunctionTable refused the new code's unwind table; stack walks through it will stop");
    }
    let back: std::collections::HashMap<u32, u32> = l.moved.iter().map(|(&o, &n)| (n, o)).collect();
    let mut rows: Vec<(u32, u32, u32)> =
        l.new_entries.iter().filter_map(|rf| back.get(&rf.begin).map(|&o| (rf.begin, o, rf.end - rf.begin + 5))).collect();
    rows.sort_unstable();
    let _ = MOVED.set((region, region + len, base, rows));
    // For the CPU sampler's reader: where each moved function went (RVAs from the image base).
    if let Ok(dir) = std::env::var("LARP_CPU_SAMPLE") {
        let mut text = format!("# xopt map: old_begin new_begin len (RVAs), base {base:#x}\n");
        for rf in &l.new_entries {
            if let Some(ob) = back.get(&rf.begin) {
                text.push_str(&format!("{ob:x} {:x} {:x}\n", rf.begin, rf.end - rf.begin));
            }
        }
        let _ = std::fs::write(std::path::Path::new(&dir).join(format!("xopt-map-{}.txt", std::process::id())), text);
    }
    let total: u64 = prof.functions.values().sum();
    let covered: u64 = l.moved.keys().map(|f| prof.samples(*f)).sum();
    Ok(Laid {
        moved: l.moved.len(),
        moved_bytes: l.new_entries.iter().map(|rf| (rf.end - rf.begin) as u64).sum(),
        sampled_share: if total > 0 { covered as f64 / total as f64 } else { 0.0 },
        pinned_by_layer: pins.len(),
        proven_pairs: report.instructions_paired,
        region,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    /// `LARP_XOPT_TEST_DLL=<dll>`: a DLL exporting `run(char*, int) -> int` (prints results into the buffer)
    /// and `seh_test(int) -> int` (faults deep in a recursion, caught by `__except` above it). Its
    /// functions are moved in reverse order; both must give the same answers after.
    #[test]
    fn moved_dll_runs_the_same() {
        let Ok(path) = std::env::var("LARP_XOPT_TEST_DLL") else {
            eprintln!("LARP_XOPT_TEST_DLL not set; skipped");
            return;
        };
        let bytes = std::fs::read(&path).unwrap();
        let wide: Vec<u16> = path.encode_utf16().chain(Some(0)).collect();
        // SAFETY: loads a test DLL.
        let module = unsafe { LoadLibraryW(wide.as_ptr()) };
        assert!(!module.is_null());
        type Run = unsafe extern "C" fn(*mut u8, i32) -> i32;
        type Seh = unsafe extern "C" fn(i32) -> i32;
        // SAFETY: the test DLL's exports, with these signatures.
        let (run, seh): (Run, Seh) = unsafe {
            (
                std::mem::transmute(GetProcAddress(module, c"run".as_ptr().cast()).unwrap()),
                std::mem::transmute(GetProcAddress(module, c"seh_test".as_ptr().cast()).unwrap()),
            )
        };
        let call = || {
            let mut buf = vec![0u8; 1 << 16];
            // SAFETY: as declared.
            let n = unsafe { run(buf.as_mut_ptr(), buf.len() as i32) };
            buf.truncate(n as usize);
            // SAFETY: as declared.
            (buf, unsafe { seh(40) }, unsafe { seh(-1) })
        };
        let before = call();
        assert_eq!(before.1, -12345);
        // Every movable function, hottest last: the reverse of the file's order.
        let file = Pe::parse(bytes.clone()).unwrap();
        let an = analyze::analyze(&file, &HashSet::new()).unwrap();
        let mut prof = String::new();
        for (k, f) in an.funcs.iter().enumerate() {
            prof.push_str(&format!("f {:x} {}\n", f.rf.begin, k + 1));
            // Heat on every other instruction of the first half of the functions, so many split.
            if k % 2 == 0 {
                for (j, i) in f.insts.iter().enumerate() {
                    if j % 2 == 0 {
                        prof.push_str(&format!("b {:x} 60\n", i.ip() - file.image_base));
                    }
                }
            }
        }
        let pp = std::env::temp_dir().join(format!("xopt-test-{}.txt", std::process::id()));
        std::fs::write(&pp, prof).unwrap();
        let image = LoadedImage { module, path: path.clone().into(), info: larp_pe::ImageInfo::parse(&bytes).unwrap() };
        // SAFETY: nothing else runs the DLL meanwhile.
        let laid = unsafe { optimise_layout(&image, pp.to_str().unwrap()) }.unwrap();
        std::mem::forget(image);
        assert!(laid.moved > 1000, "moved {}", laid.moved);
        let after = call();
        assert_eq!(String::from_utf8_lossy(&before.0), String::from_utf8_lossy(&after.0));
        assert_eq!(before.1, after.1);
        assert_eq!(before.2, after.2);
        eprintln!("moved {} functions ({} bytes), {} proven pairs; outputs equal; seh {}", laid.moved, laid.moved_bytes, laid.proven_pairs, after.1);
    }
}
