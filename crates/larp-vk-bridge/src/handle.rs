//! Win32 NT handles of shared D3D12 objects (`ID3D12Device::CreateSharedHandle`).
//!
//! Importing an NT handle into Vulkan (`VkImportMemoryWin32HandleInfoKHR`,
//! `vkImportSemaphoreWin32HandleKHR`) does not hand the handle over: the
//! payload is referenced by the Vulkan object, and the handle stays ours to
//! close. A [`SharedHandle`] closes its handle when dropped, so the usual life
//! is export, import, drop: the handle lives only across the import, and the
//! D3D12 object and the Vulkan object keep the shared payload alive.

use std::sync::atomic::{AtomicUsize, Ordering};

/// What a handle was exported from, which picks the Vulkan handle type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandleKind {
    /// An `ID3D12Heap` (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_HEAP_BIT`).
    Heap,
    /// A committed `ID3D12Resource` (`D3D12_RESOURCE_BIT`, dedicated import).
    Resource,
    /// An `ID3D12Fence` (`VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT`).
    Fence,
}

static LIVE: AtomicUsize = AtomicUsize::new(0);
static EVER: AtomicUsize = AtomicUsize::new(0);

/// An owned NT handle, closed on drop.
#[derive(Debug)]
pub struct SharedHandle {
    raw: isize,
    kind: HandleKind,
}

impl SharedHandle {
    /// Takes ownership of `raw`.
    ///
    /// # Safety
    /// `raw` is an open NT handle that nothing else closes.
    pub unsafe fn from_raw(raw: isize, kind: HandleKind) -> Self {
        LIVE.fetch_add(1, Ordering::Relaxed);
        EVER.fetch_add(1, Ordering::Relaxed);
        Self { raw, kind }
    }

    pub fn raw(&self) -> isize {
        self.raw
    }

    pub fn kind(&self) -> HandleKind {
        self.kind
    }

    /// Handles open now, process-wide.
    pub fn live() -> usize {
        LIVE.load(Ordering::Relaxed)
    }

    /// Handles ever taken, process-wide.
    pub fn ever() -> usize {
        EVER.load(Ordering::Relaxed)
    }
}

impl Drop for SharedHandle {
    fn drop(&mut self) {
        #[cfg(windows)]
        // SAFETY: the handle is ours (`from_raw`) and closed once, here.
        unsafe {
            let _ = windows::Win32::Foundation::CloseHandle(windows::Win32::Foundation::HANDLE(
                self.raw as *mut core::ffi::c_void,
            ));
        }
        LIVE.fetch_sub(1, Ordering::Relaxed);
    }
}

// SAFETY: an NT handle is a process-wide value usable from any thread.
unsafe impl Send for SharedHandle {}
unsafe impl Sync for SharedHandle {}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use windows::Win32::Foundation::{GetHandleInformation, HANDLE};
    use windows::Win32::System::Threading::CreateEventW;

    /// A real NT handle (an event) is open while owned and closed on drop.
    #[test]
    fn a_shared_handle_is_closed_once_on_drop() {
        let event = unsafe { CreateEventW(None, false, false, None) }.unwrap();
        let live = SharedHandle::live();
        let h = unsafe { SharedHandle::from_raw(event.0 as isize, HandleKind::Fence) };
        assert_eq!(SharedHandle::live(), live + 1);
        let mut flags = 0u32;
        assert!(unsafe { GetHandleInformation(HANDLE(h.raw() as _), &mut flags) }.is_ok());
        drop(h);
        assert_eq!(SharedHandle::live(), live);
        assert!(
            unsafe { GetHandleInformation(event, &mut flags) }.is_err(),
            "closed on drop"
        );
    }
}
