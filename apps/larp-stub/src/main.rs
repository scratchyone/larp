//! Permanent thin `larp.exe` host stub.
//!
//! Keeps the host executable path and PE hash constant across engine updates
//! so NVIDIA's per-exe `.nvph` / `DXCache` stays warm. Exports the D3D12
//! Agility SDK 620 data symbols and embeds the GTA VI HiDPI icon, then loads
//! `larp_engine.dll` (or `LARP_ENGINE_DLL`) and calls `larp_engine_main`.

#![cfg_attr(all(windows, panic = "abort", not(test)), no_std)]
#![cfg_attr(all(windows, panic = "abort", not(test)), no_main)]

#[cfg(windows)]
mod win {
    use core::ffi::c_void;
    use core::ptr;
    use core::sync::atomic::AtomicU32;

    use windows_sys::Win32::Foundation::{GetLastError, HMODULE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::WriteFile;
    use windows_sys::Win32::System::Console::{GetStdHandle, STD_ERROR_HANDLE};
    use windows_sys::Win32::System::Environment::GetEnvironmentVariableW;
    use windows_sys::Win32::System::LibraryLoader::{
        GetModuleFileNameW, GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW,
        LoadLibraryW,
    };
    use windows_sys::Win32::System::Memory::{GetProcessHeap, HEAP_ZERO_MEMORY, HeapAlloc, HeapFree};

    /// D3D12 Agility SDK 1.620.2 version read by `d3d12.dll` on first load.
    /// Kept in writable `.data` as an `AtomicU32` so `larp_engine.dll`'s
    /// `agility::choose()` can adjust it (e.g. `LARP_AGILITY=0` or another
    /// `D3D12\\D3D12Core.dll` version) before `d3d12.dll` is delay-loaded.
    #[unsafe(no_mangle)]
    #[used]
    pub static D3D12SDKVersion: AtomicU32 = AtomicU32::new(620);

    /// Pointer to a NUL-terminated Agility SDK relative path (`const char*`).
    #[repr(transparent)]
    pub struct SdkPath(*const u8);

    // SAFETY: points to a static NUL-terminated C string literal.
    unsafe impl Sync for SdkPath {}

    #[unsafe(no_mangle)]
    #[used]
    pub static D3D12SDKPath: SdkPath = SdkPath(c".\\D3D12\\".as_ptr().cast());

    const PATH_CAP: usize = 32_768;

    const ENV_VAR_W: &[u16] = &[
        b'L' as u16, b'A' as u16, b'R' as u16, b'P' as u16, b'_' as u16,
        b'E' as u16, b'N' as u16, b'G' as u16, b'I' as u16, b'N' as u16,
        b'E' as u16, b'_' as u16, b'D' as u16, b'L' as u16, b'L' as u16,
        0,
    ];

    const DEFAULT_DLL_W: &[u16] = &[
        b'l' as u16, b'a' as u16, b'r' as u16, b'p' as u16, b'_' as u16,
        b'e' as u16, b'n' as u16, b'g' as u16, b'i' as u16, b'n' as u16,
        b'e' as u16, b'.' as u16, b'd' as u16, b'l' as u16, b'l' as u16,
        0,
    ];

    struct WideBuf {
        ptr: *mut u16,
        cap: usize,
    }

    impl WideBuf {
        fn alloc(cap: usize) -> Option<Self> {
            // SAFETY: allocates a zeroed buffer on the process heap.
            let raw = unsafe {
                let heap = GetProcessHeap();
                if heap.is_null() {
                    return None;
                }
                HeapAlloc(heap, HEAP_ZERO_MEMORY, cap * core::mem::size_of::<u16>())
            };
            if raw.is_null() {
                None
            } else {
                Some(Self { ptr: raw.cast::<u16>(), cap })
            }
        }

        fn as_slice(&self, len: usize) -> &[u16] {
            let n = len.min(self.cap);
            // SAFETY: buffer owns `self.cap` initialized `u16` elements.
            unsafe { core::slice::from_raw_parts(self.ptr, n) }
        }

        fn as_mut_slice(&mut self) -> &mut [u16] {
            // SAFETY: buffer owns `self.cap` initialized `u16` elements.
            unsafe { core::slice::from_raw_parts_mut(self.ptr, self.cap) }
        }
    }

    impl Drop for WideBuf {
        fn drop(&mut self) {
            // SAFETY: pointer was allocated by `HeapAlloc(GetProcessHeap(), ...)`.
            unsafe {
                let heap = GetProcessHeap();
                if !heap.is_null() {
                    HeapFree(heap, 0, self.ptr.cast::<c_void>());
                }
            }
        }
    }

    fn write_stderr(bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        // SAFETY: writes to the process standard error handle if valid.
        unsafe {
            let handle = GetStdHandle(STD_ERROR_HANDLE);
            if handle.is_null() || handle == INVALID_HANDLE_VALUE {
                return;
            }
            let mut written = 0u32;
            WriteFile(handle, bytes.as_ptr(), bytes.len() as u32, &mut written, ptr::null_mut());
        }
    }

    fn write_stderr_wide_ascii_lossy(wide: &[u16]) {
        let mut chunk = [0u8; 256];
        let mut n = 0usize;
        for &u in wide {
            if u == 0 {
                break;
            }
            let b = if (0x20..=0x7E).contains(&u) { u as u8 } else { b'?' };
            chunk[n] = b;
            n += 1;
            if n == chunk.len() {
                write_stderr(&chunk);
                n = 0;
            }
        }
        if n > 0 {
            write_stderr(&chunk[..n]);
        }
    }

    fn write_stderr_u32(mut v: u32) {
        let mut buf = [0u8; 10];
        let mut i = buf.len();
        if v == 0 {
            write_stderr(b"0");
            return;
        }
        while v > 0 {
            i -= 1;
            buf[i] = b'0' + (v % 10) as u8;
            v /= 10;
        }
        write_stderr(&buf[i..]);
    }

    fn trim_wide(s: &[u16]) -> &[u16] {
        let is_ws = |&c: &u16| matches!(c, 0x20 | 0x09 | 0x0A | 0x0D);
        let mut start = 0;
        let mut end = s.len();
        while start < end && is_ws(&s[start]) {
            start += 1;
        }
        while end > start && is_ws(&s[end - 1]) {
            end -= 1;
        }
        &s[start..end]
    }

    fn has_sep(s: &[u16]) -> bool {
        s.iter().any(|&c| c == b'\\' as u16 || c == b'/' as u16)
    }

    fn build_beside_exe(file_w: &[u16], out: &mut WideBuf) -> Option<usize> {
        let slice = out.as_mut_slice();
        // SAFETY: `slice` has `PATH_CAP` elements; `GetModuleFileNameW` NUL-terminates.
        let exe_len = unsafe {
            GetModuleFileNameW(ptr::null_mut(), slice.as_mut_ptr(), slice.len() as u32)
        } as usize;
        if exe_len == 0 || exe_len >= slice.len() {
            return None;
        }
        let dir_len = slice[..exe_len]
            .iter()
            .rposition(|&c| c == b'\\' as u16 || c == b'/' as u16)
            .map_or(0, |i| i + 1);
        if dir_len + file_w.len() > slice.len() {
            return None;
        }
        slice[dir_len..dir_len + file_w.len()].copy_from_slice(file_w);
        Some(dir_len + file_w.len() - 1)
    }

    fn load_engine() -> Result<HMODULE, (&'static [u8], u32)> {
        let env_buf = WideBuf::alloc(PATH_CAP).ok_or((b"out of memory\r\n".as_slice(), 0))?;
        let mut path_buf = WideBuf::alloc(PATH_CAP).ok_or((b"out of memory\r\n".as_slice(), 0))?;

        // SAFETY: NUL-terminated env var name and writable output buffer.
        let env_len = unsafe {
            GetEnvironmentVariableW(ENV_VAR_W.as_ptr(), env_buf.ptr, env_buf.cap as u32)
        } as usize;

        if env_len > 0 && env_len < env_buf.cap {
            let trimmed = trim_wide(env_buf.as_slice(env_len));
            if !trimmed.is_empty() {
                if has_sep(trimmed) {
                    let dst = path_buf.as_mut_slice();
                    if trimmed.len() + 1 <= dst.len() {
                        dst[..trimmed.len()].copy_from_slice(trimmed);
                        dst[trimmed.len()] = 0;
                        // SAFETY: NUL-terminated path with directory separator.
                        let module = unsafe {
                            LoadLibraryExW(
                                path_buf.ptr,
                                ptr::null_mut(),
                                LOAD_WITH_ALTERED_SEARCH_PATH,
                            )
                        };
                        if !module.is_null() {
                            return Ok(module);
                        }
                        // SAFETY: Win32 thread-local last error.
                        let err = unsafe { GetLastError() };
                        write_stderr(b"larp.exe: failed to load LARP_ENGINE_DLL '");
                        write_stderr_wide_ascii_lossy(trimmed);
                        write_stderr(b"' (Win32 error ");
                        write_stderr_u32(err);
                        write_stderr(b")\r\n");
                        return Err((b"", err));
                    }
                } else {
                    // Bare filename in LARP_ENGINE_DLL: try beside larp.exe first, then standard search.
                    let mut name_with_nul = [0u16; 260];
                    if trimmed.len() + 1 <= name_with_nul.len() {
                        name_with_nul[..trimmed.len()].copy_from_slice(trimmed);
                        name_with_nul[trimmed.len()] = 0;
                        if build_beside_exe(&name_with_nul[..=trimmed.len()], &mut path_buf).is_some()
                        {
                            // SAFETY: NUL-terminated full path beside larp.exe.
                            let module = unsafe { LoadLibraryW(path_buf.ptr) };
                            if !module.is_null() {
                                return Ok(module);
                            }
                        }
                        // SAFETY: NUL-terminated DLL filename.
                        let module = unsafe { LoadLibraryW(name_with_nul.as_ptr()) };
                        if !module.is_null() {
                            return Ok(module);
                        }
                        // SAFETY: Win32 thread-local last error.
                        let err = unsafe { GetLastError() };
                        write_stderr(b"larp.exe: failed to load LARP_ENGINE_DLL '");
                        write_stderr_wide_ascii_lossy(trimmed);
                        write_stderr(b"' (Win32 error ");
                        write_stderr_u32(err);
                        write_stderr(b")\r\n");
                        return Err((b"", err));
                    }
                }
            }
        }

        let used_beside = build_beside_exe(DEFAULT_DLL_W, &mut path_buf);
        let module = if used_beside.is_some() {
            // SAFETY: NUL-terminated path to larp_engine.dll beside larp.exe.
            unsafe { LoadLibraryW(path_buf.ptr) }
        } else {
            // SAFETY: NUL-terminated constant string.
            unsafe { LoadLibraryW(DEFAULT_DLL_W.as_ptr()) }
        };
        if !module.is_null() {
            return Ok(module);
        }
        // SAFETY: Win32 thread-local last error.
        let err = unsafe { GetLastError() };
        write_stderr(b"larp.exe: failed to load ");
        if let Some(len) = used_beside {
            write_stderr_wide_ascii_lossy(path_buf.as_slice(len));
        } else {
            write_stderr(b"larp_engine.dll");
        }
        write_stderr(b" (Win32 error ");
        write_stderr_u32(err);
        write_stderr(b")\r\n");
        Err((b"", err))
    }

    pub fn run() -> i32 {
        // Keep Agility SDK exports rooted in the final binary.
        // SAFETY: volatile reads of our own static symbols.
        unsafe {
            let _ = ptr::read_volatile(&raw const D3D12SDKVersion);
            let _ = ptr::read_volatile(&raw const D3D12SDKPath);
        }

        let module = match load_engine() {
            Ok(m) => m,
            Err((msg, _)) => {
                write_stderr(msg);
                return 1;
            }
        };

        // SAFETY: `module` is a valid HMODULE and symbol name is NUL-terminated ASCII.
        let proc = unsafe { GetProcAddress(module, c"larp_engine_main".as_ptr().cast()) };
        let Some(entry_fn) = proc else {
            // SAFETY: Win32 thread-local last error.
            let err = unsafe { GetLastError() };
            write_stderr(b"larp.exe: missing export 'larp_engine_main' in engine DLL (Win32 error ");
            write_stderr_u32(err);
            write_stderr(b")\r\n");
            return 1;
        };

        // SAFETY: `larp_engine_main` has signature `extern "C" fn() -> i32`.
        let engine_main: unsafe extern "C" fn() -> i32 =
            unsafe { core::mem::transmute(entry_fn) };
        // SAFETY: invoking the engine entry point. Do not FreeLibrary on return;
        // let ExitProcess tear down background threads and driver state cleanly.
        unsafe { engine_main() }
    }
}

#[cfg(all(windows, panic = "abort", not(test)))]
#[unsafe(no_mangle)]
pub extern "C" fn main() -> i32 {
    win::run()
}

#[cfg(all(windows, panic = "abort", not(test)))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: terminates the process cleanly on an impossible stub panic.
    unsafe { windows_sys::Win32::System::Threading::ExitProcess(1) }
}

#[cfg(all(windows, not(panic = "abort"), not(test)))]
fn main() -> std::process::ExitCode {
    std::process::ExitCode::from(win::run().clamp(0, 255) as u8)
}

#[cfg(not(windows))]
fn main() {
    eprintln!("larp-stub is a Windows-only host executable.");
    std::process::exit(1);
}
