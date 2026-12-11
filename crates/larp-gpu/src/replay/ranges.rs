//! The run's addresses, held for the player (`larp replay`, HOME-3059).
//!
//! A capture lists in `ranges.tsv` every block of memory whose address the
//! title or the card saw (HOME-3048's `mem::ranges_tsv`): one block per
//! line, its start and its length in hex (`0x` optional) and `w` for a
//! reservation the runtime made with `MEM_WRITE_WATCH` (`-` otherwise),
//! separated by tabs or spaces; `#` starts a comment, and a first line
//! whose first word is `start` is a header. Blocks may overlap or nest (a
//! block inside a reservation); they are merged. The player reserves each
//! merged block (`MEM_RESERVE`, with `MEM_WRITE_WATCH` where marked, no
//! access) before anything else of its own can take the address, and
//! commits inside it as the run did (`super::play::commit`).
//!
//! Before anything else means before the engine's own allocator has made
//! its first arena: mimalloc's blocks come from `VirtualAlloc` with an
//! address hint from 2 TiB up, D3D12 and the driver take address space
//! when the device is made, and both could land on a block. So
//! [`reserve_from_command_line`] is the first thing `larp_engine_main`
//! does, and it allocates nothing on the heap: it reads the command line
//! the process was given, the file into memory of its own from
//! `VirtualAlloc`, and parses and reserves from there. What it cannot
//! cover: the engine DLL's own image and the DLLs it imports, which the
//! loader places before any code of the engine runs, and `larp.exe`'s
//! stub, whose heap and image are older still; a block one of them took is
//! named in the failure ([`failure_text`]).
//!
//! A block whose address was taken fails the run (it could not play as
//! the run did), named with what holds it.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// One block of the run: where it starts, how long it is, and whether the
/// runtime reserved it with `MEM_WRITE_WATCH` (larp's watch journal reads
/// those pages' write bits).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub struct Range {
    pub start: usize,
    pub len: usize,
    pub watch: bool,
}

impl Range {
    fn end(&self) -> usize {
        self.start + self.len
    }
}

/// The system's allocation granularity: where a reservation may start.
pub const GRANULE: usize = 64 * 1024;
const PAGE: usize = 4096;

/// What is wrong with a ranges file, by its line (from 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParseError {
    /// Not two hex numbers and an optional `w` or `-`.
    Malformed { line: usize },
    /// A block of no length, or one that runs past the address space.
    Empty { line: usize },
    /// More blocks than room was made for (a caller's bug).
    TooMany,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            ParseError::Malformed { line } => {
                write!(
                    f,
                    "line {line}: not a start and a length in hex, and `w` or `-`"
                )
            }
            ParseError::Empty { line } => write!(
                f,
                "line {line}: a block of no length, or past the address space"
            ),
            ParseError::TooMany => write!(f, "more blocks than lines"),
        }
    }
}

/// How many blocks `text` can hold at most: its lines.
pub fn line_bound(text: &[u8]) -> usize {
    text.iter().filter(|&&b| b == b'\n').count() + 1
}

fn hex(word: &[u8]) -> Option<usize> {
    let word = word
        .strip_prefix(b"0x")
        .or_else(|| word.strip_prefix(b"0X"))
        .unwrap_or(word);
    if word.is_empty() || word.len() > 16 {
        return None;
    }
    let mut v: u64 = 0;
    for &c in word {
        let d = match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => return None,
        };
        v = (v << 4) | u64::from(d);
    }
    usize::try_from(v).ok()
}

/// Parses `text` into `out` (room for [`line_bound`] blocks) and makes of
/// them the reservations to hold, sorted: each widened to whole 64 KiB
/// granules at its start and pages at its end, and blocks that overlap or
/// nest (a block inside a reservation) merged into one, watched if any of
/// them is. The count. Allocates nothing.
pub fn parse(text: &[u8], out: &mut [Range]) -> Result<usize, ParseError> {
    let mut n = 0;
    for (i, raw) in text.split(|&b| b == b'\n').enumerate() {
        let line = i + 1;
        let body = match raw.iter().position(|&b| b == b'#') {
            Some(at) => &raw[..at],
            None => raw,
        };
        let mut words = body
            .split(|b| b.is_ascii_whitespace() || *b == b',')
            .filter(|w| !w.is_empty());
        let Some(first) = words.next() else { continue };
        if line == 1 && first.eq_ignore_ascii_case(b"start") {
            continue;
        }
        let (Some(start), Some(len)) = (hex(first), words.next().and_then(hex)) else {
            return Err(ParseError::Malformed { line });
        };
        let watch = match words.next() {
            None | Some(b"-") => false,
            Some(b"w") | Some(b"W") => true,
            Some(_) => return Err(ParseError::Malformed { line }),
        };
        if words.next().is_some() {
            return Err(ParseError::Malformed { line });
        }
        let Some(end) = start
            .checked_add(len)
            .filter(|_| len != 0)
            .and_then(|e| e.checked_add(PAGE - 1))
        else {
            return Err(ParseError::Empty { line });
        };
        let start = start & !(GRANULE - 1);
        let end = end & !(PAGE - 1);
        let slot = out.get_mut(n).ok_or(ParseError::TooMany)?;
        *slot = Range {
            start,
            len: end - start,
            watch,
        };
        n += 1;
    }
    let ranges = &mut out[..n];
    ranges.sort_unstable();
    let mut kept = 0;
    for i in 0..n {
        let r = ranges[i];
        if kept > 0 && r.start < ranges[kept - 1].end() {
            let last = &mut ranges[kept - 1];
            let end = last.end().max(r.end());
            last.len = end - last.start;
            last.watch |= r.watch;
        } else {
            ranges[kept] = r;
            kept += 1;
        }
    }
    Ok(kept)
}

// ----------------------------------------------------------------------------
// The command line

/// The next argument of a Windows command line from `*at`, unquoted as the
/// C runtime does (`"` groups, `\"` is a quote, `2n` backslashes before a
/// quote are `n`, `""` inside quotes is a quote), into `out`; its length,
/// or `None` past the last. An argument longer than `out` is cut.
pub fn next_arg(line: &[u16], at: &mut usize, out: &mut [u16]) -> Option<usize> {
    const SPACE: u16 = b' ' as u16;
    const TAB: u16 = b'\t' as u16;
    const QUOTE: u16 = b'"' as u16;
    const SLASH: u16 = b'\\' as u16;
    let mut i = *at;
    while i < line.len() && (line[i] == SPACE || line[i] == TAB) {
        i += 1;
    }
    if i >= line.len() || line[i] == 0 {
        *at = i;
        return None;
    }
    let mut n = 0;
    let mut push = |c: u16, n: &mut usize| {
        if *n < out.len() {
            out[*n] = c;
        }
        *n += 1;
    };
    let mut quoted = false;
    while i < line.len() && line[i] != 0 {
        let c = line[i];
        if !quoted && (c == SPACE || c == TAB) {
            break;
        }
        if c == SLASH {
            let mut slashes = 0;
            while i < line.len() && line[i] == SLASH {
                slashes += 1;
                i += 1;
            }
            if i < line.len() && line[i] == QUOTE {
                for _ in 0..slashes / 2 {
                    push(SLASH, &mut n);
                }
                if slashes % 2 == 1 {
                    push(QUOTE, &mut n);
                    i += 1;
                }
            } else {
                for _ in 0..slashes {
                    push(SLASH, &mut n);
                }
            }
            continue;
        }
        if c == QUOTE {
            if quoted && line.get(i + 1) == Some(&QUOTE) {
                push(QUOTE, &mut n);
                i += 2;
                continue;
            }
            quoted = !quoted;
            i += 1;
            continue;
        }
        push(c, &mut n);
        i += 1;
    }
    *at = i;
    Some(n.min(out.len()))
}

fn is(arg: &[u16], s: &str) -> bool {
    arg.len() == s.len() && arg.iter().zip(s.bytes()).all(|(&a, b)| a == u16::from(b))
}

fn starts(arg: &[u16], s: &str) -> bool {
    arg.len() >= s.len() && arg.iter().zip(s.bytes()).all(|(&a, b)| a == u16::from(b))
}

/// The capture folder of a `larp replay <dir> ...` command line (the whole
/// line, the program's name first), into `out`; its length, or `None` for
/// any other command. Options may come before the folder: `--lang` (the
/// global one), `--frames`, `--repeat` and `--out` take a value, as the
/// next argument or after `=`.
pub fn peek_replay_dir(line: &[u16], out: &mut [u16]) -> Option<usize> {
    const TAKES_VALUE: [&str; 5] = ["--lang", "--frames", "--repeat", "--out", "--repeat-index"];
    let mut at = 0;
    next_arg(line, &mut at, out)?;
    let mut in_replay = false;
    let mut skip_value = false;
    while let Some(n) = next_arg(line, &mut at, out) {
        let arg = &out[..n];
        if skip_value {
            skip_value = false;
            continue;
        }
        if starts(arg, "-") {
            skip_value = TAKES_VALUE.iter().any(|o| is(arg, o));
            continue;
        }
        if !in_replay {
            if !is(arg, "replay") {
                return None;
            }
            in_replay = true;
            continue;
        }
        return Some(n);
    }
    None
}

// ----------------------------------------------------------------------------
// The reservations

/// A block and whether the player holds it now.
#[derive(Clone, Copy, Debug, Default)]
struct Held {
    range: Range,
    held: bool,
    /// The block's address was taken when it was to be reserved.
    collided: bool,
}

/// The table of blocks: memory of its own from `VirtualAlloc`, never freed.
struct Table {
    at: *mut Held,
    len: usize,
}

// SAFETY: the table is only touched behind `TABLE`'s lock.
unsafe impl Send for Table {}

static TABLE: Mutex<Table> = Mutex::new(Table {
    at: std::ptr::null_mut(),
    len: 0,
});
/// What the early reservation came to: 0 not tried, 1 held, 2 failed.
static EARLY: AtomicUsize = AtomicUsize::new(0);
static EARLY_FAILURE: Mutex<Option<Failure>> = Mutex::new(None);

fn table() -> std::sync::MutexGuard<'static, Table> {
    TABLE.lock().unwrap_or_else(|e| e.into_inner())
}

impl Table {
    fn blocks(&mut self) -> &mut [Held] {
        if self.at.is_null() {
            return &mut [];
        }
        // SAFETY: `at` holds `len` initialized entries, ours behind the lock.
        unsafe { std::slice::from_raw_parts_mut(self.at, self.len) }
    }
}

/// Why the run's addresses are not held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    /// The ranges file could not be opened or read (Win32 error).
    Read {
        error: u32,
    },
    Parse(ParseError),
    /// Blocks whose address something else had taken ([`collisions`]).
    Collisions {
        count: usize,
    },
    /// Room for the file or the table could not be had.
    NoMemory,
}

#[cfg(windows)]
mod os {
    use super::*;
    use windows_sys::Win32::Foundation::{
        CloseHandle, GENERIC_READ, GetLastError, INVALID_HANDLE_VALUE,
    };
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_ATTRIBUTE_NORMAL, FILE_SHARE_READ, GetFileSizeEx, OPEN_EXISTING, ReadFile,
    };
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
        VirtualFree,
    };

    /// Reads the file at `path` (NUL-terminated) into memory of its own;
    /// `(address, length)`, to be given back with [`free`].
    pub(super) fn read(path: &[u16]) -> Result<(*mut u8, usize), Failure> {
        // SAFETY: a NUL-terminated path; the handle is closed below.
        let file = unsafe {
            CreateFileW(
                path.as_ptr(),
                GENERIC_READ,
                FILE_SHARE_READ,
                std::ptr::null(),
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL,
                std::ptr::null_mut(),
            )
        };
        if file == INVALID_HANDLE_VALUE {
            // SAFETY: thread-local last error.
            return Err(Failure::Read {
                error: unsafe { GetLastError() },
            });
        }
        let result = (|| {
            let mut size = 0i64;
            // SAFETY: our open handle and a local.
            if unsafe { GetFileSizeEx(file, &mut size) } == 0 {
                // SAFETY: thread-local last error.
                return Err(Failure::Read {
                    error: unsafe { GetLastError() },
                });
            }
            let len = usize::try_from(size).map_err(|_| Failure::NoMemory)?;
            let at = alloc(len.max(1))?;
            let mut done = 0usize;
            while done < len {
                let want = (len - done).min(1 << 30) as u32;
                let mut got = 0u32;
                // SAFETY: `at` has room for `len` bytes.
                let ok =
                    unsafe { ReadFile(file, at.add(done), want, &mut got, std::ptr::null_mut()) };
                if ok == 0 || got == 0 {
                    // SAFETY: thread-local last error.
                    let error = unsafe { GetLastError() };
                    free(at);
                    return Err(Failure::Read { error });
                }
                done += got as usize;
            }
            Ok((at, len))
        })();
        // SAFETY: our handle.
        unsafe { CloseHandle(file) };
        result
    }

    pub(super) fn alloc(len: usize) -> Result<*mut u8, Failure> {
        // SAFETY: plain committed memory at an address the system picks.
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        if at.is_null() {
            Err(Failure::NoMemory)
        } else {
            Ok(at.cast())
        }
    }

    pub(super) fn free(at: *mut u8) {
        // SAFETY: memory of ours from `alloc`.
        unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE) };
    }

    /// Reserves `r` exactly where it is; whether it was had there.
    pub(super) fn reserve(r: Range) -> bool {
        /// `MEM_WRITE_WATCH` (windows-sys does not name it).
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        let kind = if r.watch {
            MEM_RESERVE | MEM_WRITE_WATCH
        } else {
            MEM_RESERVE
        };
        // SAFETY: a reservation at a fixed address; nothing is touched.
        let at = unsafe { VirtualAlloc(r.start as *const _, r.len, kind, PAGE_NOACCESS) };
        if at as usize == r.start {
            return true;
        }
        if !at.is_null() {
            // SAFETY: what was just reserved, elsewhere.
            unsafe { VirtualFree(at, 0, MEM_RELEASE) };
        }
        false
    }

    pub(super) fn release(r: Range) -> bool {
        // SAFETY: a reservation of ours, made by `reserve`.
        unsafe { VirtualFree(r.start as *mut _, 0, MEM_RELEASE) != 0 }
    }

    /// What holds the address `at`, for the failure's text.
    pub(super) fn holder(at: usize) -> String {
        use windows_sys::Win32::System::LibraryLoader::GetModuleFileNameW;
        use windows_sys::Win32::System::Memory::{
            MEM_FREE, MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery,
        };
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query into a local.
        let n = unsafe {
            VirtualQuery(
                at as *const _,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if n == 0 {
            return "nothing the system reports (outside the address space?)".into();
        }
        let base = info.AllocationBase as usize;
        let what = match (info.State, info.Type) {
            (MEM_FREE, _) => "free now (taken in part, or racing)".to_string(),
            (_, MEM_IMAGE) => {
                let mut name = [0u16; 1024];
                // SAFETY: an image's allocation base is its module handle.
                let len =
                    unsafe { GetModuleFileNameW(base as _, name.as_mut_ptr(), name.len() as u32) }
                        as usize;
                if len > 0 {
                    format!("the image {}", String::from_utf16_lossy(&name[..len]))
                } else {
                    "an image (mapped, not loaded as a module)".to_string()
                }
            }
            (_, MEM_MAPPED) => "a mapped view (file or section)".to_string(),
            (_, MEM_PRIVATE) => {
                "private memory (a heap, a stack, an allocator's arena or the driver's)".to_string()
            }
            _ => format!("memory of type {:#x}", info.Type),
        };
        format!(
            "{what}, allocation {base:#x}, region {:#x}+{:#x}, state {:#x}",
            info.BaseAddress as usize, info.RegionSize, info.State
        )
    }
}

/// Reads `path` (NUL-terminated UTF-16) and reserves every block in it,
/// keeping the table for [`take`]; the count held. Allocates nothing on
/// the heap. On [`Failure::Collisions`] every block that could be had is
/// held all the same, and [`collisions`] names the rest.
#[cfg(windows)]
pub fn reserve_file(path: &[u16]) -> Result<usize, Failure> {
    let (text, len) = os::read(path)?;
    // SAFETY: `os::read` filled `len` bytes there.
    let bytes = unsafe { std::slice::from_raw_parts(text, len) };
    let bound = line_bound(bytes);
    let entries = match os::alloc(bound * size_of::<Held>()) {
        Ok(t) => t.cast::<Held>(),
        Err(e) => {
            os::free(text);
            return Err(e);
        }
    };
    let parsed = {
        // SAFETY: zeroed committed memory for `bound` entries; `Range` is
        // two integers, so zero is a value.
        let ranges = unsafe { std::slice::from_raw_parts_mut(entries.cast::<Range>(), bound) };
        parse(bytes, ranges)
    };
    os::free(text);
    let n = match parsed {
        Ok(n) => n,
        Err(e) => {
            os::free(entries.cast());
            return Err(Failure::Parse(e));
        }
    };
    // The ranges were parsed into the front of the table as `Range`s; lay
    // them out as `Held`s (twice as wide) from the back so none is
    // overwritten before it is read.
    for i in (0..n).rev() {
        // SAFETY: entry `i` as a `Range` lies at or before entry `i` as a
        // `Held`; reading it before the write keeps it.
        unsafe {
            let r = entries.cast::<Range>().add(i).read();
            entries.add(i).write(Held {
                range: r,
                held: false,
                collided: false,
            });
        }
    }
    let mut t = table();
    for b in t.blocks() {
        if b.held {
            os::release(b.range);
        }
    }
    *t = Table {
        at: entries,
        len: n,
    };
    let mut collided = 0;
    for b in t.blocks() {
        b.held = os::reserve(b.range);
        b.collided = !b.held;
        collided += usize::from(b.collided);
    }
    if collided > 0 {
        Err(Failure::Collisions { count: collided })
    } else {
        Ok(n)
    }
}

/// The early reservation: if this process's command line is `larp replay
/// <dir> ...`, reserves every block of `<dir>/ranges.tsv`. For the very
/// start of `larp_engine_main`, before anything allocates; its outcome is
/// kept for [`early`]. Allocates nothing on the heap.
#[cfg(windows)]
pub fn reserve_from_command_line() {
    use windows_sys::Win32::System::Environment::GetCommandLineW;
    const ROOM: usize = 4096;
    // SAFETY: the process's command line, NUL-terminated, lives as long as
    // the process.
    let line = unsafe {
        let at = GetCommandLineW();
        let mut n = 0;
        while *at.add(n) != 0 {
            n += 1;
        }
        std::slice::from_raw_parts(at, n)
    };
    let mut path = [0u16; ROOM];
    let Some(n) = peek_replay_dir(line, &mut path[..ROOM - 32]) else {
        return;
    };
    let mut len = n;
    if len > 0 && path[len - 1] != u16::from(b'\\') && path[len - 1] != u16::from(b'/') {
        path[len] = u16::from(b'\\');
        len += 1;
    }
    for b in "ranges.tsv".bytes() {
        path[len] = u16::from(b);
        len += 1;
    }
    path[len] = 0;
    let outcome = reserve_file(&path[..=len]);
    EARLY.store(if outcome.is_ok() { 1 } else { 2 }, Ordering::Release);
    if let Err(f) = outcome {
        *EARLY_FAILURE.lock().unwrap_or_else(|e| e.into_inner()) = Some(f);
    }
}

/// What the early reservation came to: `None` if it did not run (no
/// `larp replay` command line), else the blocks held or why not.
pub fn early() -> Option<Result<usize, Failure>> {
    match EARLY.load(Ordering::Acquire) {
        0 => None,
        1 => Some(Ok(held().len())),
        _ => Some(Err(EARLY_FAILURE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .unwrap_or(Failure::NoMemory))),
    }
}

/// The blocks held now.
pub fn held() -> Vec<Range> {
    table()
        .blocks()
        .iter()
        .filter(|b| b.held)
        .map(|b| b.range)
        .collect()
}

/// The blocks whose address something else had taken.
pub fn collisions() -> Vec<Range> {
    table()
        .blocks()
        .iter()
        .filter(|b| b.collided)
        .map(|b| b.range)
        .collect()
}

/// Gives up the held block that starts at `start` and is at least `len`
/// long, right before the player places memory there as the run did;
/// whether one was held. A block is given up whole: `ranges.tsv` lists the
/// run's blocks one for one.
#[cfg(windows)]
pub fn take(start: usize, len: usize) -> bool {
    let mut t = table();
    let blocks = t.blocks();
    let Ok(i) = blocks.binary_search_by_key(&start, |b| b.range.start) else {
        return false;
    };
    let b = &mut blocks[i];
    if !b.held || b.range.len < len {
        return false;
    }
    b.held = !os::release(b.range);
    !b.held
}

/// Gives up every block still held.
#[cfg(windows)]
pub fn release_all() {
    let mut t = table();
    for b in t.blocks() {
        if b.held {
            b.held = !os::release(b.range);
        }
    }
}

/// The failure as text, naming each block whose address was taken and
/// what holds it.
pub fn failure_text(f: &Failure, path: &std::path::Path) -> String {
    match f {
        Failure::Read { error } => format!(
            "replay: cannot read {} (Win32 error {error})",
            path.display()
        ),
        Failure::Parse(e) => format!("replay: {}: {e}", path.display()),
        Failure::NoMemory => "replay: no memory for the ranges table".into(),
        Failure::Collisions { count } => {
            let mut s = format!(
                "replay: {count} of the run's blocks ({}) are taken in this process, so it cannot play as the run did:",
                path.display()
            );
            for r in collisions() {
                #[cfg(windows)]
                let who = os::holder(r.start);
                #[cfg(not(windows))]
                let who = String::new();
                s.push_str(&format!("\n  {:#x}+{:#x}: {who}", r.start, r.len));
            }
            s
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(text: &str) -> Result<Vec<Range>, ParseError> {
        let mut out = vec![Range::default(); line_bound(text.as_bytes())];
        let n = parse(text.as_bytes(), &mut out)?;
        out.truncate(n);
        Ok(out)
    }

    fn r(start: usize, len: usize, watch: bool) -> Range {
        Range { start, len, watch }
    }

    #[test]
    fn ranges_parse_hex_with_flags_comments_and_a_header_sorted() {
        let text = "start\tlen\tw\n7ff00000\t20000\tw\n# the heaps\n\n0x10000 1000 - # one page\r\n0X20000,0x10000\n";
        assert_eq!(
            parsed(text).unwrap(),
            [
                r(0x10000, 0x1000, false),
                r(0x20000, 0x10000, false),
                r(0x7ff0_0000, 0x20000, true)
            ]
        );
    }

    #[test]
    fn ranges_widen_to_granules_and_pages_and_merge_nested_and_overlapping_blocks() {
        // A watched reservation with two blocks inside it, one running past
        // its end; an unaligned block alone; two blocks that only touch stay apart.
        let text = "100000\t40000\tw\n110000\t1000\t-\n13f000\t3000\t-\n215123\t10\t-\n300000\t10000\t-\n310000\t10000\tw\n";
        assert_eq!(
            parsed(text).unwrap(),
            [
                r(0x100000, 0x42000, true),
                r(0x210000, 0x6000, false),
                r(0x300000, 0x10000, false),
                r(0x310000, 0x10000, true),
            ]
        );
        assert_eq!(
            parsed("10000\t1\t-\n10800\t1\tw\n").unwrap(),
            [r(0x10000, 0x1000, true)]
        );
    }

    #[test]
    fn ranges_refuse_bad_lines_by_their_number() {
        assert_eq!(
            parsed("0x10000\t0x1000\nzz\t1\n"),
            Err(ParseError::Malformed { line: 2 })
        );
        assert_eq!(parsed("0x10000\n"), Err(ParseError::Malformed { line: 1 }));
        assert_eq!(
            parsed("0x10000 1 x\n"),
            Err(ParseError::Malformed { line: 1 })
        );
        assert_eq!(
            parsed("0x10000 1 w w\n"),
            Err(ParseError::Malformed { line: 1 })
        );
        assert_eq!(parsed("0x10000\t0\n"), Err(ParseError::Empty { line: 1 }));
        assert_eq!(
            parsed("ffffffffffff0000\t20000\n"),
            Err(ParseError::Empty { line: 1 })
        );
        assert_eq!(parsed("start 1\n"), Ok(vec![]));
        assert_eq!(
            parsed("0x10000 1\nstart 1\n"),
            Err(ParseError::Malformed { line: 2 })
        );
    }

    #[test]
    fn ranges_parse_into_too_little_room_says_so() {
        let mut out = [Range::default(); 1];
        assert_eq!(
            parse(b"0x10000 1\n0x20000 1", &mut out),
            Err(ParseError::TooMany)
        );
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().collect()
    }

    fn args(line: &str) -> Vec<String> {
        let line = wide(line);
        let mut at = 0;
        let mut out = [0u16; 256];
        let mut v = Vec::new();
        while let Some(n) = next_arg(&line, &mut at, &mut out) {
            v.push(String::from_utf16_lossy(&out[..n]));
        }
        v
    }

    #[test]
    fn command_lines_split_as_the_c_runtime_does() {
        assert_eq!(
            args(r#"larp.exe  replay "C:\cap dir\x" --out o"#),
            ["larp.exe", "replay", r"C:\cap dir\x", "--out", "o"]
        );
        assert_eq!(
            args(r#"a "b\"c" d\\"e f" g\h"#),
            ["a", r#"b"c"#, r"d\e f", r"g\h"]
        );
        assert_eq!(args(r#"a "x""y" "C:\dir\\""#), ["a", r#"x"y"#, r"C:\dir\"]);
        assert_eq!(args("   "), Vec::<String>::new());
    }

    fn peek(line: &str) -> Option<String> {
        let mut out = [0u16; 256];
        peek_replay_dir(&wide(line), &mut out).map(|n| String::from_utf16_lossy(&out[..n]))
    }

    #[test]
    fn the_replay_folder_is_found_past_options() {
        assert_eq!(
            peek(r"larp.exe replay D:\caps\one"),
            Some(r"D:\caps\one".into())
        );
        assert_eq!(
            peek(r#""C:\larp\larp.exe" --lang de replay --frames 0:4 --repeat=3 --out o "D:\a b""#),
            Some(r"D:\a b".into())
        );
        assert_eq!(
            peek("larp.exe --lang=de replay --out o x"),
            Some("x".into())
        );
        assert_eq!(peek("larp.exe run game.exe replay"), None);
        assert_eq!(peek("larp.exe replay-diff a b"), None);
        assert_eq!(peek("larp.exe replay --frames 0:4"), None);
        assert_eq!(peek("larp.exe"), None);
    }

    #[cfg(windows)]
    #[test]
    fn blocks_are_held_given_up_and_a_taken_one_is_named() {
        use windows_sys::Win32::System::Memory::{
            MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualAlloc,
            VirtualFree, VirtualQuery,
        };
        // Three free 64 KiB-aligned blocks: reserve a span, then let it go.
        let span = 4 * GRANULE;
        // SAFETY: a reservation of ours, released at once.
        // (Top down: away from where the heaps grow while the test runs.)
        const MEM_TOP_DOWN: u32 = 0x0010_0000;
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                span,
                MEM_RESERVE | MEM_TOP_DOWN,
                PAGE_NOACCESS,
            )
        } as usize;
        assert_ne!(base, 0);
        // SAFETY: ours.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
        let dir = std::env::temp_dir().join(format!("larp-ranges-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("ranges.tsv");
        std::fs::write(
            &file,
            format!(
                "{:#x}\t{:#x}\tw\n{:#x}\t{:#x}\t-\n",
                base,
                GRANULE,
                base + 2 * GRANULE,
                GRANULE
            ),
        )
        .unwrap();
        let path: Vec<u16> = file.as_os_str().encode_wide_nul();
        let first = reserve_file(&path);
        assert_eq!(
            first,
            Ok(2),
            "{}",
            first.map_or_else(|f| failure_text(&f, &file), |_| String::new())
        );
        let state = |at: usize| {
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a query into a local.
            unsafe {
                VirtualQuery(
                    at as *const _,
                    &mut info,
                    size_of::<MEMORY_BASIC_INFORMATION>(),
                )
            };
            info.State
        };
        assert_eq!(state(base), MEM_RESERVE);
        assert_eq!(state(base + 2 * GRANULE), MEM_RESERVE);
        assert!(take(base, GRANULE));
        assert!(!take(base, GRANULE), "given up once");
        assert!(!take(base + GRANULE, 1), "never listed");
        assert_eq!(held(), [r(base + 2 * GRANULE, GRANULE, false)]);
        release_all();
        assert!(held().is_empty());

        // Something of the process's takes the second block first.
        // SAFETY: a reservation of ours at a free address.
        let squatter = unsafe {
            VirtualAlloc(
                (base + 2 * GRANULE) as *const _,
                GRANULE,
                MEM_RESERVE,
                PAGE_NOACCESS,
            )
        } as usize;
        assert_eq!(squatter, base + 2 * GRANULE);
        assert_eq!(reserve_file(&path), Err(Failure::Collisions { count: 1 }));
        assert_eq!(
            held(),
            [r(base, GRANULE, true)],
            "the rest are held all the same"
        );
        let text = failure_text(&Failure::Collisions { count: 1 }, &file);
        assert!(
            text.contains(&format!(
                "{:#x}+{:#x}: private memory",
                base + 2 * GRANULE,
                GRANULE
            )),
            "{text}"
        );
        release_all();
        // SAFETY: ours.
        unsafe { VirtualFree(squatter as *mut _, 0, MEM_RELEASE) };

        let missing: Vec<u16> = dir.join("none.tsv").as_os_str().encode_wide_nul();
        assert!(matches!(reserve_file(&missing), Err(Failure::Read { .. })));
        std::fs::write(&file, "0x10000 1 x\n").unwrap();
        assert_eq!(
            reserve_file(&path),
            Err(Failure::Parse(ParseError::Malformed { line: 1 }))
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    trait WideNul {
        fn encode_wide_nul(&self) -> Vec<u16>;
    }

    #[cfg(windows)]
    impl WideNul for std::ffi::OsStr {
        fn encode_wide_nul(&self) -> Vec<u16> {
            use std::os::windows::ffi::OsStrExt;
            self.encode_wide().chain([0]).collect()
        }
    }
}
