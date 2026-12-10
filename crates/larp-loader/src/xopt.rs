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
    let an = analyze::analyze(&old, &pins)?;
    let prof = layout::Profile::read(profile)?;
    let order = layout::order(&an, &prof);
    let plan = rewrite::Plan { order };
    let probe = rewrite::plan_layout(&old, &an, &plan, (size.div_ceil(1 << 16) << 16) as u32)?;
    let len = probe.text.len() + 4096;
    let region = region_above(base, size, len).context("no free block within reach above the image")?;
    let text_rva = (region - base) as u32;
    let l = rewrite::plan_layout(&old, &an, &plan, text_rva)?;
    // Prove it before writing anything.
    let mut new = old.with_code_at(text_rva, &l.text);
    for (rva, b) in &l.patches {
        new.bytes_mut(*rva, b.len() as u32).context("patch outside the image")?.copy_from_slice(b);
    }
    let report = validate::validate_with(&old, &new, Some(&l.new_entries))?;
    drop(new);
    if !report.failures.is_empty() {
        for f in report.failures.iter().take(10) {
            tracing::warn!("xopt: proof failed: {f}");
        }
        bail!("{} proofs failed; the layout is left as it was", report.failures.len());
    }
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
    // For the CPU sampler's reader: where each moved function went (RVAs from the image base).
    if let Ok(dir) = std::env::var("LARP_CPU_SAMPLE") {
        let mut text = format!("# xopt map: old_begin new_begin len (RVAs), base {base:#x}\n");
        let back: std::collections::HashMap<u32, u32> = l.moved.iter().map(|(&o, &n)| (n, o)).collect();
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
