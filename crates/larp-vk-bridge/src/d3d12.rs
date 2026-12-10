//! The D3D12 side on Windows: the shared fence and heaps, and [`Live`], the
//! bridge as `larp-gpu` holds it (Vulkan device on the D3D12 adapter, the
//! window, the submitter and the shared timeline).

use std::sync::{Arc, Mutex};

use ash::vk as avk;
use windows::Win32::Foundation::GENERIC_ALL;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::PCWSTR;

use crate::handle::{HandleKind, SharedHandle};
use crate::heaps::{BLOCK, Piece, TitleHeaps};
use crate::timeline::{Handoff, Timeline, TimelineError};
use crate::vk::{DeviceWindow, Dispatch, Memory, OpenOptions, Pipeline, Submitter, Vk};
use crate::window::Range;
use crate::{Bridge, Fallback, Policy, Program};

/// The D3D12 adapter's LUID as Vulkan's `deviceLUID` bytes.
pub fn luid(device: &ID3D12Device) -> [u8; 8] {
    // SAFETY: plain query.
    let l = unsafe { device.GetAdapterLuid() };
    let mut out = [0u8; 8];
    out[..4].copy_from_slice(&l.LowPart.to_le_bytes());
    out[4..].copy_from_slice(&l.HighPart.to_le_bytes());
    out
}

fn share(
    device: &ID3D12Device,
    object: &ID3D12DeviceChild,
    kind: HandleKind,
) -> windows::core::Result<SharedHandle> {
    // SAFETY: a live shareable object; the handle returned is ours to close.
    let h = unsafe { device.CreateSharedHandle(object, None, GENERIC_ALL.0, PCWSTR::null()) }?;
    // SAFETY: a fresh NT handle nothing else owns.
    Ok(unsafe { SharedHandle::from_raw(h.0 as isize, kind) })
}

/// A fence created shared, and its NT handle.
pub fn export_fence(
    device: &ID3D12Device,
    start: u64,
) -> windows::core::Result<(ID3D12Fence, SharedHandle)> {
    // SAFETY: plain creation.
    let fence: ID3D12Fence = unsafe { device.CreateFence(start, D3D12_FENCE_FLAG_SHARED) }?;
    let handle = share(
        device,
        &windows::core::Interface::cast(&fence)?,
        HandleKind::Fence,
    )?;
    Ok((fence, handle))
}

/// A buffer heap of `size` bytes created shared, and its NT handle.
pub fn export_heap(
    device: &ID3D12Device,
    size: u64,
) -> windows::core::Result<(ID3D12Heap, SharedHandle)> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        Alignment: u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT),
        Flags: D3D12_HEAP_FLAG_SHARED | D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: a valid description.
    unsafe { device.CreateHeap(&desc, &mut heap) }?;
    let heap =
        heap.ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_FAIL))?;
    let handle = share(
        device,
        &windows::core::Interface::cast(&heap)?,
        HandleKind::Heap,
    )?;
    Ok((heap, handle))
}

/// The shared timeline: a D3D12 fence and the Vulkan semaphore imported
/// from it, and the values handed out.
pub struct SharedFence {
    pub fence: ID3D12Fence,
    pub semaphore: avk::Semaphore,
    timeline: Mutex<Timeline>,
}

impl SharedFence {
    /// Creates the fence shared, imports it, and closes the handle (the
    /// semaphore and the fence keep the payload).
    pub fn create(device: &ID3D12Device, vk: &Vk) -> Result<Self, Fallback> {
        let (fence, handle) = export_fence(device, 0)
            .map_err(|e| Fallback::NoInterop(format!("shared fence: {e}")))?;
        let semaphore = vk
            .import_fence(&handle)
            .map_err(|e| Fallback::NoInterop(e.to_string()))?;
        drop(handle);
        Ok(Self {
            fence,
            semaphore,
            timeline: Mutex::new(Timeline::new(0)),
        })
    }

    pub fn handoff(&self) -> Result<Handoff, TimelineError> {
        self.timeline
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .handoff()
    }

    /// Reads the fence and checks it against the values handed out.
    pub fn observe(&self) -> Result<u64, TimelineError> {
        // SAFETY: plain query.
        let now = unsafe { self.fence.GetCompletedValue() };
        self.timeline
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .observe(now)?;
        Ok(now)
    }
}

/// A block of title memory ([`crate::heaps`]): a D3D12 heap created shared,
/// its memory imported into Vulkan and bound into the window at the
/// block's title address, and a D3D12 buffer placed over the whole heap,
/// through which D3D12 lists copy into and out of the same bytes.
pub struct Block {
    pub heap: ID3D12Heap,
    pub buffer: ID3D12Resource,
    memory: Memory,
}

/// The bridge as `larp-gpu` holds it.
pub struct Live {
    pub vk: Arc<Vk>,
    pub bridge: Bridge<Vk>,
    pub fence: SharedFence,
    submitter: Option<Submitter>,
    window: Mutex<Option<DeviceWindow>>,
    heaps: Mutex<Vec<(ID3D12Heap, Memory)>>,
    title: Mutex<TitleHeaps<Block>>,
}

/// A placed buffer over the whole of `heap` (`bytes` bytes), for copies.
fn placed_over(
    device: &ID3D12Device,
    heap: &ID3D12Heap,
    bytes: u64,
) -> windows::core::Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: a valid description at offset 0 of a buffer heap that size.
    unsafe {
        device.CreatePlacedResource(
            heap,
            0,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut buffer,
        )
    }?;
    buffer.ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_FAIL))
}

impl Live {
    /// Opens Vulkan on `device`'s adapter, shares a fence, and makes the
    /// window for `window` (title base and length, on 64 KiB) when the device
    /// can bind sparse buffers.
    pub fn open(
        device: &ID3D12Device,
        policy: Policy,
        host_wave: u32,
        window: Option<Range>,
    ) -> Result<Self, Fallback> {
        let vk = Vk::open(&OpenOptions {
            luid: Some(luid(device)),
            interop: true,
        })
        .map_err(|e| Fallback::NoDevice(e.to_string()))?;
        vk.caps().baseline()?;
        if !vk.caps().win32_interop {
            return Err(Fallback::NoInterop(
                "no VK_KHR_external_memory_win32 / VK_KHR_external_semaphore_win32".into(),
            ));
        }
        let vk = Arc::new(vk);
        let fence = SharedFence::create(device, &vk)?;
        let submitter =
            Submitter::new(&vk, fence.semaphore).map_err(|e| Fallback::NoDevice(e.to_string()))?;
        let made = match window {
            Some(r) => match vk.create_window(r.start, r.len, true) {
                Ok(w) => Some(w),
                Err(e) => {
                    tracing::warn!("vk-bridge: no window ({e}); every dispatch stays on D3D12");
                    None
                }
            },
            None => None,
        };
        let bridge = Bridge::new(Arc::clone(&vk), policy, host_wave, true);
        bridge.set_window(made.as_ref().map(|w| w.window.clone()));
        Ok(Self {
            vk,
            bridge,
            fence,
            submitter: Some(submitter),
            window: Mutex::new(made),
            heaps: Mutex::new(Vec::new()),
            title: Mutex::new(
                TitleHeaps::new(BLOCK).map_err(|e| Fallback::NoDevice(e.to_string()))?,
            ),
        })
    }

    /// The title range `r` behind the window, cut at its blocks: each part
    /// with the D3D12 buffer placed over its block's shared heap (the part
    /// is at `piece.offset` there). Blocks not made yet are made: a heap
    /// created with `D3D12_HEAP_FLAG_SHARED`, imported, bound into the
    /// window at the block's title address. A failure leaves the blocks made
    /// before it.
    pub fn mirror(
        &self,
        device: &ID3D12Device,
        r: Range,
    ) -> Result<Vec<(Piece, ID3D12Resource)>, Fallback> {
        let mut title = self.title.lock().unwrap_or_else(|e| e.into_inner());
        if !title.holds(r) {
            let mut window = self.window.lock().unwrap_or_else(|e| e.into_inner());
            let w = window.as_mut().ok_or(Fallback::NotInWindow)?;
            let whole = w.window.title_range();
            let inside =
                r.start >= whole.start && r.end().zip(whole.end()).is_some_and(|(e, end)| e <= end);
            if !inside {
                return Err(Fallback::NotInWindow);
            }
            let made = title.ensure(r, |block| self.make_block(device, w, block));
            self.bridge.set_window(Some(w.window.clone()));
            made.map_err(|e| Fallback::Mirror(e.to_string()))?;
        }
        let pieces = title
            .pieces(r)
            .ok_or_else(|| Fallback::Mirror("a block went missing".into()))?;
        Ok(pieces
            .into_iter()
            .map(|(p, b)| (p, b.buffer.clone()))
            .collect())
    }

    fn make_block(
        &self,
        device: &ID3D12Device,
        w: &mut DeviceWindow,
        block: Range,
    ) -> Result<Block, String> {
        let (heap, handle) =
            export_heap(device, block.len).map_err(|e| format!("shared heap: {e}"))?;
        let buffer =
            placed_over(device, &heap, block.len).map_err(|e| format!("placed buffer: {e}"))?;
        let memory = self
            .vk
            .import_heap(&handle, block.len)
            .map_err(|e| e.to_string())?;
        drop(handle);
        if let Err(e) = self.vk.bind(w, block, Some((&memory, 0))) {
            self.vk.free(memory);
            return Err(e.to_string());
        }
        tracing::debug!(
            block = format_args!("{:#x}", block.start),
            bytes = block.len,
            "vk-bridge: title block made (shared heap bound into the window)"
        );
        Ok(Block {
            heap,
            buffer,
            memory,
        })
    }

    /// Bytes of title memory behind the window, in blocks.
    pub fn mirrored_bytes(&self) -> u64 {
        self.title.lock().map(|t| t.bytes()).unwrap_or(0)
    }

    /// Makes a shared D3D12 heap for the title range `title`, imports it and
    /// binds it into the window there. The heap is D3D12's to place
    /// resources in; the same bytes are then at `title + va_base` for Vulkan.
    pub fn share_heap(&self, device: &ID3D12Device, title: Range) -> Result<ID3D12Heap, String> {
        let mut window = self.window.lock().unwrap_or_else(|e| e.into_inner());
        let w = window.as_mut().ok_or("no window")?;
        let (heap, handle) =
            export_heap(device, title.len).map_err(|e| format!("shared heap: {e}"))?;
        let memory = self
            .vk
            .import_heap(&handle, title.len)
            .map_err(|e| e.to_string())?;
        drop(handle);
        if let Err(e) = self.vk.bind(w, title, Some((&memory, 0))) {
            self.vk.free(memory);
            return Err(e.to_string());
        }
        self.bridge.set_window(Some(w.window.clone()));
        self.heaps
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((heap.clone(), memory));
        Ok(heap)
    }

    /// Runs `dispatches` on Vulkan between the work already on `queue` and
    /// the work sent to it next: `queue` signals, Vulkan waits and runs and
    /// signals, `queue` waits. Returns the values used. The caller has sent
    /// (`ExecuteCommandLists`) everything the dispatches must follow.
    pub fn run(
        &self,
        queue: &ID3D12CommandQueue,
        dispatches: &[(Arc<Program<Pipeline>>, [u32; 3], Vec<u32>, [u64; 2], u64)],
    ) -> Result<Handoff, String> {
        let va_base = self.bridge.va_base().ok_or("no window")?;
        let h = self.fence.handoff().map_err(|e| e.to_string())?;
        let list: Vec<Dispatch<'_>> = dispatches
            .iter()
            .map(|(p, groups, user, heaps, code)| Dispatch {
                pipeline: &p.pipeline,
                push: crate::push_for(p, va_base, *heaps, *code, user),
                groups: *groups,
                label: u64::from_be_bytes(p.id.0[..8].try_into().expect("8 bytes")),
            })
            .collect();
        // SAFETY: a live fence and queue.
        unsafe { queue.Signal(&self.fence.fence, h.d3d12_signal) }
            .map_err(|e| format!("Signal: {e}"))?;
        let submitter = self.submitter.as_ref().ok_or("closed")?;
        // On a refusal D3D12 is not made to wait for a value nothing signals;
        // the caller runs the dispatches on D3D12 after the signal.
        submitter
            .submit(&self.vk, &list, h.d3d12_signal, h.vk_signal)
            .map_err(|e| e.to_string())?;
        // SAFETY: a live fence and queue.
        unsafe { queue.Wait(&self.fence.fence, h.vk_signal) }.map_err(|e| format!("Wait: {e}"))?;
        Ok(h)
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        let _ = self.vk.wait_semaphore(
            self.fence.semaphore,
            self.fence.timeline.lock().map(|t| t.issued()).unwrap_or(0),
            2_000_000_000,
        );
        for p in self.bridge.drain() {
            if let Ok(p) = Arc::try_unwrap(p) {
                self.vk.destroy_pipeline(p.pipeline);
            }
        }
        if let Some(w) = self.window.lock().unwrap_or_else(|e| e.into_inner()).take() {
            self.vk.destroy_window(w);
        }
        for (_, b) in self.title.lock().unwrap_or_else(|e| e.into_inner()).drain() {
            self.vk.free(b.memory);
        }
        for (_, m) in self
            .heaps
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain(..)
        {
            self.vk.free(m);
        }
        // The submitter's pool, then the semaphore; the device goes with the last `Arc<Vk>`.
        if let Some(s) = self.submitter.take() {
            s.destroy(&self.vk);
        }
        self.vk.destroy_semaphore(self.fence.semaphore);
    }
}
