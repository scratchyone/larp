//! A look at the title's UI for building on it, `LARP_UIDIAG_DIR=<folder>`:
//! every movie the UI runtime's store hands over is written there once (by
//! its tag and length), and the objects of one UI data provider, given by
//! the build as its constructor, are dumped there whenever they change,
//! with the memory their pointers lead to. Nothing happens without the
//! variable. What is written describes the user's own copy of the title and
//! stays on their machine.

#[cfg(windows)]
pub use imp::*;

#[cfg(windows)]
mod imp {
    use std::collections::HashSet;
    use std::ffi::c_void;
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Mutex, OnceLock, PoisonError};
    use std::time::Duration;

    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
        PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY, VirtualQuery,
    };

    /// The most bytes one dump writes.
    const DUMP_BUDGET: usize = 24 << 20;
    /// How far pointers are followed from the provider.
    const DEPTH: u32 = 4;
    /// The bytes read at each address a pointer leads to.
    const FOLLOWED_BYTES: usize = 0x400;

    fn dir() -> Option<&'static PathBuf> {
        static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
        DIR.get_or_init(|| {
            let dir = std::env::var_os("LARP_UIDIAG_DIR").filter(|d| !d.is_empty()).map(PathBuf::from)?;
            std::fs::create_dir_all(&dir).ok()?;
            Some(dir)
        })
        .as_ref()
    }

    pub fn enabled() -> bool {
        dir().is_some()
    }

    static IMAGE: Mutex<(usize, usize)> = Mutex::new((0, 0));

    fn image() -> (usize, usize) {
        *IMAGE.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether `len` bytes at `at` are committed and readable.
    fn readable(at: usize, len: usize) -> bool {
        if at < 0x10000 || at.checked_add(len).is_none() {
            return false;
        }
        let mut from = at;
        while from < at + len {
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a query of our own process's address space.
            let got = unsafe {
                VirtualQuery(from as *const c_void, &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>())
            };
            if got == 0 || info.State != MEM_COMMIT {
                return false;
            }
            let ok = matches!(
                info.Protect & 0xFF,
                PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE
            );
            if !ok {
                return false;
            }
            from = info.BaseAddress as usize + info.RegionSize;
        }
        true
    }

    fn copy(at: usize, len: usize) -> Option<Vec<u8>> {
        if !readable(at, len) {
            return None;
        }
        let mut out = vec![0u8; len];
        // SAFETY: committed and readable just now; another thread may change
        // it, which a diagnostic copy accepts.
        unsafe { std::ptr::copy_nonoverlapping(at as *const u8, out.as_mut_ptr(), len) };
        Some(out)
    }

    /// Movies already written, by tag and length.
    static MOVIES: Mutex<Option<HashSet<(String, usize)>>> = Mutex::new(None);

    /// One answer of the movie address function: `kind` of the request,
    /// the name it asked for, and the address text the title answered.
    pub fn movie(kind: u32, name: &str, answer: &str) {
        let Some(dir) = dir() else { return };
        tracing::info!(kind, name, answer, "uidiag: movie");
        if kind != 0 {
            return;
        }
        let Some((fields, tag)) = answer.strip_prefix("memory:$").and_then(|a| a.split_once(':')) else {
            return;
        };
        let mut fields = fields.split(',');
        let (Some(Ok(address)), Some(Ok(len))) = (
            fields.next().map(|f| usize::from_str_radix(f, 16)),
            fields.next().map(str::parse::<usize>),
        ) else {
            return;
        };
        {
            let mut seen = MOVIES.lock().unwrap_or_else(PoisonError::into_inner);
            if !seen.get_or_insert_with(HashSet::new).insert((tag.to_owned(), len)) {
                return;
            }
        }
        let Some(bytes) = copy(address, len) else { return };
        let safe: String = format!("{tag}_{name}")
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.' { c } else { '_' })
            .take(120)
            .collect();
        let path = dir.join(format!("movie_{safe}_{len}.gfx"));
        if let Err(error) = std::fs::write(&path, bytes) {
            tracing::warn!(%error, "uidiag: movie not written");
        }
    }

    /// The providers seen, by address, in the order they were made.
    static PROVIDERS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    static PROVIDER_ORIGINAL: AtomicUsize = AtomicUsize::new(0);

    extern "system" fn provider_made(this: usize, a: usize, b: usize, c: usize) -> usize {
        // SAFETY: the constructor as it was, same arguments.
        let original: extern "system" fn(usize, usize, usize, usize) -> usize =
            unsafe { std::mem::transmute(PROVIDER_ORIGINAL.load(Ordering::Acquire)) };
        let out = original(this, a, b, c);
        tracing::info!(this = format_args!("{this:#x}"), "uidiag: provider made");
        PROVIDERS.lock().unwrap_or_else(PoisonError::into_inner).push(this);
        out
    }

    /// A dump: records of `[u64 address][u32 length][bytes]`, the first
    /// the provider itself, after a header of the image's base and size.
    fn dump(provider: usize, size: usize, n: usize) {
        let Some(dir) = dir() else { return };
        let (base, image_len) = image();
        let mut out = Vec::new();
        out.extend_from_slice(b"UIDIAG01");
        out.extend_from_slice(&(base as u64).to_le_bytes());
        out.extend_from_slice(&(image_len as u64).to_le_bytes());
        let mut seen = HashSet::new();
        let mut todo = vec![(provider, size, 0u32)];
        while let Some((at, len, depth)) = todo.pop() {
            if out.len() > DUMP_BUDGET || !seen.insert(at) {
                continue;
            }
            let Some(bytes) = copy(at, len) else { continue };
            if depth < DEPTH {
                for word in bytes.chunks_exact(8) {
                    let p = usize::from_le_bytes(word.try_into().unwrap_or_default()) & !3;
                    let in_image = p >= base && p < base + image_len;
                    if p > 0x10000 && p < 0x7FFF_FFFF_FFFF && !in_image && !seen.contains(&p) {
                        todo.push((p, FOLLOWED_BYTES, depth + 1));
                    }
                }
            }
            out.extend_from_slice(&(at as u64).to_le_bytes());
            out.extend_from_slice(&(len as u32).to_le_bytes());
            out.extend_from_slice(&bytes);
        }
        let path = dir.join(format!("provider_{provider:x}_{n:03}.bin"));
        match std::fs::File::create(&path).and_then(|mut f| f.write_all(&out)) {
            Ok(()) => tracing::info!(path = %path.display(), bytes = out.len(), "uidiag: provider dumped"),
            Err(error) => tracing::warn!(%error, "uidiag: provider not dumped"),
        }
    }

    /// Watches each provider: dumps it when the bytes at `watch` (a list of
    /// offsets of counts and pointers in it) change.
    fn watch(size: usize, watched: &'static [usize]) {
        let mut last: Vec<(usize, Vec<u8>)> = Vec::new();
        let mut whole: Vec<(usize, Vec<u8>, std::time::Instant)> = Vec::new();
        let mut n = 0usize;
        loop {
            std::thread::sleep(Duration::from_millis(400));
            let providers = PROVIDERS.lock().unwrap_or_else(PoisonError::into_inner).clone();
            for p in providers {
                let mut key = Vec::new();
                for &w in watched {
                    if let Some(b) = copy(p + w, 16) {
                        key.extend_from_slice(&b);
                    }
                }
                let changed = match last.iter_mut().find(|(q, _)| *q == p) {
                    Some((_, k)) if *k == key => false,
                    Some((_, k)) => {
                        *k = key;
                        true
                    }
                    None => {
                        last.push((p, key));
                        true
                    }
                };
                let now = std::time::Instant::now();
                let all = copy(p, size).unwrap_or_default();
                let drifted = match whole.iter_mut().find(|(q, ..)| *q == p) {
                    Some((_, b, t)) if *b != all && now.duration_since(*t) >= Duration::from_secs(5) => {
                        *b = all;
                        *t = now;
                        true
                    }
                    Some(_) => false,
                    None => {
                        whole.push((p, all, now));
                        false
                    }
                };
                if (changed || drifted) && n < 400 {
                    dump(p, size, n);
                    n += 1;
                }
            }
        }
    }

    /// Where a build keeps the provider looked at.
    #[derive(Clone, Copy, Debug)]
    pub struct Provider {
        /// Its constructor (`this` in rcx), and its first whole instructions.
        pub constructor: usize,
        pub entry: &'static [u8],
        /// Its size, read from the title's reflection data.
        pub size: usize,
        /// Offsets whose change starts a dump.
        pub watched: &'static [usize],
    }

    /// The settings app's data provider in Series 1.0.2.1
    /// (`game_scarlett_master.exe` the hooks table knows): its constructor,
    /// the reflected size, and the item source's group array and setting
    /// count (item source at +0x1008: groups at +0x218, count at +0x228).
    /// The whole provider changing also dumps it, at most every 5 s.
    pub const SETTINGS_PROVIDER: Provider = Provider {
        constructor: 0x5b8_8900,
        entry: &[0x56, 0x57, 0x48, 0x83, 0xEC, 0x38],
        size: 7056,
        watched: &[0x1008 + 0x218, 0x1008 + 0x228],
    };

    /// Places the provider hook and starts the watcher.
    ///
    /// # Safety
    /// `base` is the mapped image of the build `provider` names, and no
    /// title thread runs yet.
    pub unsafe fn install(base: usize, image_len: usize, provider: Provider) {
        if !enabled() {
            return;
        }
        *IMAGE.lock().unwrap_or_else(PoisonError::into_inner) = (base, image_len);
        // SAFETY: per the caller; the detour compares the entry first.
        match unsafe {
            larp_loader::detour(
                base + provider.constructor,
                provider.entry,
                &[],
                provider_made as *const () as usize,
                &PROVIDER_ORIGINAL,
            )
        } {
            Ok(()) => {
                tracing::info!("uidiag: provider hook placed");
                let (size, watched) = (provider.size, provider.watched);
                std::thread::spawn(move || watch(size, watched));
            }
            Err(error) => tracing::warn!(%error, "uidiag: provider hook not placed"),
        }
    }
}
