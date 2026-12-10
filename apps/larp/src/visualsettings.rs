//! The title's visual settings getter (`larp_game::hooks::Hooks::visual_settings_get`),
//! detoured before the title runs so its init functions see the overrides:
//! `LARP_VISUALSETTINGS=<ini>` returns the ini's value for each key it
//! names (`larp_game::visualsettings::parse_ini`), and
//! `LARP_VISUALSETTINGS_LOG=<file>` writes every distinct key hash the
//! title asks for once, with the default it passed, the value the table
//! gave, the override returned (if any) and the caller's offset.

use std::collections::HashSet;
use std::fs::File;
use std::io::{LineWriter, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use larp_game::visualsettings::{Override, parse_ini};

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static BASE: AtomicUsize = AtomicUsize::new(0);
static OVERRIDES: OnceLock<Vec<Entry>> = OnceLock::new();
static LOG: OnceLock<Mutex<Log>> = OnceLock::new();

struct Entry {
    over: Override,
    applied: AtomicBool,
}

struct Log {
    file: LineWriter<File>,
    seen: HashSet<u32>,
}

/// Places the detour when either variable is set (build 1.0.2.1 only).
pub fn install(blake3_hex: &str, base: usize) {
    let ini = std::env::var_os("LARP_VISUALSETTINGS").filter(|v| !v.is_empty());
    let log = std::env::var_os("LARP_VISUALSETTINGS_LOG").filter(|v| !v.is_empty());
    if ini.is_none() && log.is_none() {
        return;
    }
    let Some(f) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.visual_settings_get) else {
        tracing::warn!(
            "visualsettings: no getter hook for this build; LARP_VISUALSETTINGS(_LOG) ignored"
        );
        return;
    };
    let mut entries = Vec::new();
    if let Some(path) = &ini {
        match std::fs::read_to_string(path) {
            Ok(text) => {
                let (found, rejected) = parse_ini(&text);
                for r in &rejected {
                    tracing::warn!(
                        "visualsettings: {} line {}: {}, skipped",
                        path.display(),
                        r.line,
                        r.why
                    );
                }
                tracing::info!(
                    "visualsettings: {} overrides from {}",
                    found.len(),
                    path.display()
                );
                entries = found
                    .into_iter()
                    .map(|over| Entry {
                        over,
                        applied: AtomicBool::new(false),
                    })
                    .collect();
            }
            Err(error) => tracing::warn!("visualsettings: cannot read {}: {error}", path.display()),
        }
    }
    if let Some(path) = &log {
        match File::create(path) {
            Ok(file) => {
                let mut file = LineWriter::new(file);
                let _ = writeln!(file, "hash,default,value,override,caller_rva,key");
                let _ = LOG.set(Mutex::new(Log {
                    file,
                    seen: HashSet::new(),
                }));
            }
            Err(error) => {
                tracing::warn!("visualsettings: cannot write {}: {error}", path.display())
            }
        }
    }
    if entries.is_empty() && LOG.get().is_none() {
        return;
    }
    let _ = OVERRIDES.set(entries);
    BASE.store(base, Ordering::Relaxed);
    // SAFETY: this build's entry is known and compared before the jump is
    // written; the title has not started yet.
    match unsafe {
        larp_loader::detour(
            base + f.rva,
            f.entry,
            f.rip_relative,
            get as *const () as usize,
            &ORIGINAL,
        )
    } {
        Ok(()) => tracing::info!("hook: installed visual settings getter"),
        Err(error) => tracing::warn!(%error, "hook: could not install visual settings getter"),
    }
}

/// `get(hash, default) -> f32`: the return address is the caller, and it
/// is on the stack only here, before any frame of ours.
#[unsafe(naked)]
extern "system" fn get(_hash: u32, _default: f32) -> f32 {
    core::arch::naked_asm!("mov r8, [rsp]", "jmp {from}", from = sym get_from)
}

/// `get(hash, default)` called from `caller`.
extern "system" fn get_from(hash: u32, default: f32, caller: usize) -> f32 {
    type Original = extern "system" fn(u32, f32) -> f32;
    let entry = OVERRIDES.get().and_then(|e| {
        e.binary_search_by_key(&hash, |e| e.over.hash)
            .ok()
            .map(|i| &e[i])
    });
    let caller = caller.wrapping_sub(BASE.load(Ordering::Relaxed));
    let Some(log) = LOG.get() else {
        let Some(e) = entry else {
            // SAFETY: the installed detour saved the original with this ABI.
            let original: Original =
                unsafe { std::mem::transmute(ORIGINAL.load(Ordering::Acquire)) };
            return original(hash, default);
        };
        return applied(e, default, caller);
    };
    // SAFETY: as above.
    let original: Original = unsafe { std::mem::transmute(ORIGINAL.load(Ordering::Acquire)) };
    let value = original(hash, default);
    {
        let mut log = log.lock().unwrap_or_else(|e| e.into_inner());
        if log.seen.insert(hash) {
            let (over, key) = entry.map_or((String::new(), ""), |e| {
                (e.over.value.to_string(), e.over.key.as_str())
            });
            let _ = writeln!(
                log.file,
                "{hash:#010x},{default},{value},{over},{caller:#x},{key}"
            );
        }
    }
    entry.map_or(value, |e| applied(e, default, caller))
}

/// An override's value, with one line the first time it is returned.
fn applied(e: &Entry, default: f32, caller: usize) -> f32 {
    if !e.applied.swap(true, Ordering::Relaxed) {
        tracing::info!(
            "visualsettings: {} ({:#010x}) = {} from title+{caller:#x} (default {default})",
            e.over.key,
            e.over.hash,
            e.over.value
        );
    }
    e.over.value
}
