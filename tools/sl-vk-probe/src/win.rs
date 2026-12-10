//! A borderless window for the swap chains: off-screen by default (to the
//! right of every monitor, no taskbar entry, never activated), so a run on
//! Rachel's desktop shows nothing. `--onscreen` puts it on the primary
//! monitor instead (only with an explicit OK: it is visible).

use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
use windows::Win32::Graphics::Gdi::{GetMonitorInfoW, MONITORINFO, MonitorFromWindow, MONITOR_DEFAULTTOPRIMARY};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::w;

pub struct Window {
    pub hwnd: HWND,
    pub hinstance: isize,
    pub rect: [i32; 4],
}

unsafe extern "system" fn proc_(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
}

impl Window {
    pub fn new(width: i32, height: i32, onscreen: bool) -> Result<Self, String> {
        unsafe {
            let hinst = GetModuleHandleW(None).map_err(|e| e.to_string())?;
            let class = WNDCLASSW {
                lpfnWndProc: Some(proc_),
                hInstance: hinst.into(),
                lpszClassName: w!("sl_vk_probe"),
                ..Default::default()
            };
            RegisterClassW(&class);
            let (x, y) = if onscreen {
                (0, 0)
            } else {
                let vx = GetSystemMetrics(SM_XVIRTUALSCREEN);
                let vw = GetSystemMetrics(SM_CXVIRTUALSCREEN);
                (vx + vw + 256, 0)
            };
            let hwnd = CreateWindowExW(
                WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
                w!("sl_vk_probe"),
                w!("sl-vk-probe"),
                WS_POPUP,
                x,
                y,
                width,
                height,
                None,
                None,
                Some(hinst.into()),
                None,
            )
            .map_err(|e| e.to_string())?;
            let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
            Ok(Window { hwnd, hinstance: hinst.0 as isize, rect: [x, y, width, height] })
        }
    }

    pub fn pump(&self) {
        unsafe {
            let mut msg = MSG::default();
            while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
    }

    /// The monitor Windows says the window is on (primary when off-screen).
    pub fn monitor_rect(&self) -> [i32; 4] {
        unsafe {
            let m = MonitorFromWindow(self.hwnd, MONITOR_DEFAULTTOPRIMARY);
            let mut info = MONITORINFO { cbSize: size_of::<MONITORINFO>() as u32, ..Default::default() };
            let _ = GetMonitorInfoW(m, &mut info);
            let r = info.rcMonitor;
            [r.left, r.top, r.right - r.left, r.bottom - r.top]
        }
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        unsafe {
            let _ = DestroyWindow(self.hwnd);
        }
    }
}
