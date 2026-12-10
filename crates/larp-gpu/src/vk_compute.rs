//! `LARP_OPT_VK_COMPUTE=1`: compute dispatches run in-frame on Vulkan
//! through the bridge (`larp-vk-bridge`).
//!
//! Opened once with the host device: a Vulkan device on the same adapter, a
//! shared fence imported as a timeline semaphore, and the window: one sparse
//! buffer with a device address standing for title addresses
//! `0..`[`WINDOW_BYTES`]. Every compute pipeline the title creates offers its
//! container; the bridge translates it with `larp-spirv` and makes its
//! Vulkan pipeline on its own thread.
//!
//! **A dispatch on Vulkan.** At each dispatch of a program the bridge has
//! made, `crate::draw` plans it ([`Plan`]): its footprint must be closed
//! (every table entry the program names is a buffer view, no view picked by
//! index, no title memory read by address) and its user SGPRs filled from the
//! roots as the console fills them. Then:
//!
//! 1. **Title memory heaps.** The title memory it reaches is put behind the
//!    window in 16 MiB blocks, each a D3D12 heap created with
//!    `D3D12_HEAP_FLAG_SHARED`, imported into Vulkan and bound at the block's
//!    title address (`larp_vk_bridge::d3d12::Live::mirror`), with a D3D12
//!    buffer placed over the heap: one set of bytes for both APIs.
//! 2. **Console V#s.** Each table entry it names gets, at the entry's title
//!    address in the window, the V# the console's runtime writes there
//!    (`descriptor::host::buffer_vsharp`): the program reads its descriptors
//!    as the hardware does. The title's own slot keeps the layer's record.
//! 3. **In frame.** The dispatch is bound as on D3D12 (the host copies of
//!    what it reads brought up to date at submission, its writes declared for
//!    the copy back), its bytes copied from the host copies into the blocks
//!    and its V#s written there, on the title's list. The list is cut there
//!    (`crate::list`): the submission sends the part before, the queue
//!    signals the shared fence, Vulkan waits, runs the dispatch and signals,
//!    the queue waits ([`run`]) and runs the part after, which first copies
//!    what the dispatch wrote back into the host copies. Nothing waits on the
//!    CPU.
//!
//! Anything else runs on D3D12 as before, with the reason counted (a log
//! line every 65,536 dispatches). Off (the default), nothing here runs: no
//! bridge, no translation, one `bool` read per compute pipeline and per
//! dispatch.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use larp_vk_bridge::d3d12::Live;
use larp_vk_bridge::vk::Pipeline;
use larp_vk_bridge::vsharp::SLOT_BYTES;
use larp_vk_bridge::{BufferDesc, Fallback, Program, ProgramId, Range, Route};
use windows::Win32::Graphics::Direct3D12::{ID3D12CommandQueue, ID3D12Device, ID3D12Resource};

use crate::host::HostList;
use crate::shadow::Shadow;

/// Title addresses the window stands for: the range the layer's raw
/// pointers assume title GPU memory lies in (`crate::memory`, 128 GiB).
pub(crate) const WINDOW_BYTES: u64 = 128 << 30;

static LIVE: OnceLock<Option<Live>> = OnceLock::new();

/// Opens the bridge on the host device (once). A failure is logged and
/// leaves the bridge closed: everything stays on D3D12.
pub(crate) fn open(device: &ID3D12Device, host_wave: u32) {
    LIVE.get_or_init(|| {
        let policy = larp_vk_bridge::Policy::from_env();
        match Live::open(device, policy, host_wave, Some(Range::new(0, WINDOW_BYTES))) {
            Ok(live) => {
                tracing::info!(
                    device = %live.vk.caps().name,
                    subgroup32 = live.vk.caps().subgroup32,
                    sparse = live.vk.caps().sparse_buffer,
                    window = live.bridge.va_base().is_some(),
                    host_wave,
                    "vk-bridge: open (shared fence imported); dispatches with a closed footprint run on Vulkan"
                );
                Some(live)
            }
            Err(why) => {
                tracing::warn!(%why, "vk-bridge: not opened; every dispatch stays on D3D12");
                None
            }
        }
    });
}

fn live() -> Option<&'static Live> {
    LIVE.get()?.as_ref()
}

/// Offers a compute container to the bridge: its id, when the bridge is open.
pub(crate) fn offer(container: &[u8]) -> Option<ProgramId> {
    if !larp_vk_bridge::enabled() {
        return None;
    }
    if let Some(only) = subst() {
        let id = ProgramId::of(container);
        if !only.contains(&label(&id)) {
            return None;
        }
    }
    Some(live()?.bridge.prepare(container))
}

/// `LARP_VK_SUBST`: the programs that may run on Vulkan, by the 16 hex digits gpuprof names
/// them by (comma-separated); unset, every program the bridge qualifies. A measurement
/// switch for the replay A/B: one arm with it, one without the bridge.
fn subst() -> Option<&'static [u64]> {
    static ONLY: OnceLock<Option<Vec<u64>>> = OnceLock::new();
    ONLY.get_or_init(|| {
        let v = std::env::var("LARP_VK_SUBST").ok()?;
        let list: Vec<u64> = v
            .split(',')
            .filter_map(|h| u64::from_str_radix(h.trim(), 16).ok())
            .collect();
        tracing::info!(programs = ?v, "vk-bridge: LARP_VK_SUBST, only these programs may run on Vulkan");
        Some(list)
    })
    .as_deref()
}

fn label(id: &ProgramId) -> u64 {
    u64::from_be_bytes(id.0[..8].try_into().expect("8 bytes"))
}

/// Folds the bridge queue's measured submission times into per-program sums and logs each
/// program every 256 dispatches: count, mean and least GPU microseconds of one dispatch
/// (each submission here holds one).
fn times() {
    use std::collections::HashMap;
    static SUMS: std::sync::Mutex<Option<HashMap<u64, (u64, u64, u64)>>> = std::sync::Mutex::new(None);
    let got = larp_vk_bridge::vk::take_times();
    if got.is_empty() {
        return;
    }
    let mut sums = SUMS.lock().unwrap_or_else(|e| e.into_inner());
    let sums = sums.get_or_insert_with(HashMap::new);
    for (labels, ns) in got {
        let Some(&first) = labels.first() else { continue };
        let e = sums.entry(first).or_insert((0, 0, u64::MAX));
        e.0 += labels.len() as u64;
        e.1 += ns;
        e.2 = e.2.min(ns);
        if e.0 >= 256 {
            tracing::info!(
                program = %format!("{first:016x}"),
                dispatches = e.0,
                gpu_us_mean = e.1 as f64 / e.0 as f64 / 1000.0,
                gpu_us_min = e.2 as f64 / 1000.0,
                "vk-subst: Vulkan GPU time"
            );
            *e = (0, 0, u64::MAX);
        }
    }
}

/// Counts a dispatch that stays on D3D12, and logs the counts now and then.
pub(crate) fn stayed(f: &Fallback) {
    let Some(live) = live() else { return };
    live.bridge.stayed(f);
    counted(live);
}

fn counted(live: &Live) {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let every = if subst().is_some() { 1 << 10 } else { 1 << 16 };
    if SEEN.fetch_add(1, Ordering::Relaxed).is_multiple_of(every) {
        let c = live.bridge.counters();
        let (made, refused) = c.programs();
        tracing::info!(
            pipelines = made,
            refused,
            vulkan = c.vulkan(),
            mirrored_mib = live.mirrored_bytes() >> 20,
            fallbacks = ?c.fallbacks(),
            "vk-bridge: routing"
        );
    }
}

/// A copy between a host copy of title memory and a block of the window.
#[derive(Clone)]
struct Copy {
    copy: ID3D12Resource,
    copy_at: u64,
    block: ID3D12Resource,
    block_at: u64,
    len: u64,
}

/// What a dispatch on Vulkan runs at its submission ([`run`]). It holds the
/// host copies the dispatch's bytes move through until the list is reset.
#[derive(Clone)]
pub(crate) struct Run {
    program: Arc<Program<Pipeline>>,
    groups: [u32; 3],
    user: Vec<u32>,
    heaps: [u64; 2],
    _copies: Arc<[Arc<Shadow>]>,
}

/// A dispatch planned for Vulkan whose memory went in on its list: what the
/// submission runs, and the copies back the list after the cut starts with.
pub(crate) struct Cut {
    pub(crate) run: Run,
    back: Vec<Copy>,
}

/// The plan of one dispatch: the program, its user SGPRs, the V#s of the
/// table entries it names and the title ranges it reaches, each with the
/// host copy its bytes are in.
pub(crate) struct Plan {
    live: &'static Live,
    program: Arc<Program<Pipeline>>,
    run: Option<([u32; 3], Vec<u32>, [u64; 2])>,
    slots: Vec<(u64, [u8; SLOT_BYTES as usize])>,
    /// Title address, bytes, written by the program, host copy.
    bytes: Vec<(u64, u64, bool, Arc<Shadow>)>,
}

impl Plan {
    /// The plan of a dispatch of program `id`: `None` with the bridge
    /// closed; with the program not made (or refused), `None` and the reason
    /// counted.
    pub(crate) fn new(id: ProgramId) -> Option<Plan> {
        let live = live()?;
        match live.bridge.ready(id) {
            Ok(program) => Some(Plan {
                live,
                program,
                run: None,
                slots: Vec::new(),
                bytes: Vec::new(),
            }),
            Err(f) => {
                stayed(&f);
                None
            }
        }
    }

    /// The dispatch's groups, its user SGPRs (`fill(layout, count)`), and the
    /// heaps' title addresses for the push constants.
    pub(crate) fn dispatch(
        &mut self,
        groups: [u32; 3],
        fill: impl FnOnce(
            &[larp_shader::RootParam],
            u8,
        ) -> Result<Vec<u32>, larp_vk_bridge::layout::LayoutError>,
        heaps: [u64; 2],
    ) -> Result<(), Fallback> {
        let user = fill(&self.program.layout, self.program.user_sgprs)
            .map_err(|e| Fallback::Layout(e.to_string()))?;
        self.run = Some((groups, user, heaps));
        Ok(())
    }

    /// The table entry at title address `handle` holds `vsharp` for the program.
    pub(crate) fn slot(&mut self, handle: u64, vsharp: &BufferDesc) -> Result<(), Fallback> {
        let bytes = vsharp
            .slot()
            .ok_or(Fallback::OpenFootprint("a view no V# holds"))?;
        self.slots.push((handle, bytes));
        Ok(())
    }

    /// The program reaches `len` bytes at title address `address`, whose bytes
    /// are in host copy `copy`; `write`: it may store there.
    pub(crate) fn buffer(
        &mut self,
        address: u64,
        len: u64,
        write: bool,
        copy: Arc<Shadow>,
    ) -> Result<(), Fallback> {
        if copy.offset_in(address).is_none() {
            return Err(Fallback::OpenFootprint("a view outside its host copy"));
        }
        // What lies past the copy is in no buffer: as on D3D12, it is not there.
        let len = len.min(copy.left(address));
        if len > 0 {
            self.bytes.push((address, len, write, copy));
        }
        Ok(())
    }

    /// Puts the footprint behind the window (making blocks of shared heaps
    /// as needed) and routes the dispatch. The result records the copies
    /// into the window ([`Ready::record_in`]).
    pub(crate) fn finish(self) -> Result<Ready, Fallback> {
        let Some((groups, user, heaps)) = self.run else {
            return Err(Fallback::UnknownFootprint);
        };
        let host = crate::host::host().ok_or(Fallback::Disabled)?;
        let device = &host.device;
        let mut footprint: Vec<Range> = Vec::with_capacity(self.slots.len() + self.bytes.len());
        let mut slots = Vec::with_capacity(self.slots.len());
        for (handle, bytes) in &self.slots {
            let r = Range::new(*handle, SLOT_BYTES);
            for (piece, block) in self.live.mirror(device, r)? {
                let from = (piece.title - handle) as usize;
                slots.push((
                    block,
                    piece.offset,
                    bytes[from..from + piece.len as usize].to_vec(),
                ));
            }
            footprint.push(r);
        }
        let mut into = Vec::new();
        let mut back = Vec::new();
        for (address, len, write, copy) in &self.bytes {
            let r = Range::new(*address, *len);
            // SAFETY: a plain query of a live buffer.
            let base = unsafe { copy.buffer.GetGPUVirtualAddress() };
            let at = copy.gpu(*address).wrapping_sub(base);
            for (piece, block) in self.live.mirror(device, r)? {
                let c = Copy {
                    copy: copy.buffer.clone(),
                    copy_at: at + (piece.title - address),
                    block,
                    block_at: piece.offset,
                    len: piece.len,
                };
                if *write {
                    back.push(c.clone());
                }
                into.push(c);
            }
            footprint.push(r);
        }
        let program = match self.live.bridge.route(self.program.id, Some(&footprint)) {
            Route::Vulkan(p) => p,
            Route::D3d12(f) => {
                counted(self.live);
                return Err(f);
            }
        };
        counted(self.live);
        let copies: Arc<[Arc<Shadow>]> = self.bytes.into_iter().map(|(_, _, _, c)| c).collect();
        Ok(Ready {
            run: Run {
                program,
                groups,
                user,
                heaps,
                _copies: copies,
            },
            into,
            slots,
            back,
        })
    }
}

/// A routed dispatch whose copies into the window are not recorded yet.
pub(crate) struct Ready {
    run: Run,
    into: Vec<Copy>,
    /// Block, offset there, bytes: the V#s.
    slots: Vec<(ID3D12Resource, u64, Vec<u8>)>,
    back: Vec<Copy>,
}

/// Everything recorded before into `list` is done (and its writes seen)
/// before anything recorded after: the title's sync's barrier
/// (`crate::barriers::sync_on`).
fn full(list: &HostList) {
    if let Err(e) = crate::barriers::sync_on(&list.list) {
        tracing::warn!("vk-bridge: no barrier ({e})");
    }
    list.noted_barrier();
}

impl Ready {
    /// Records into `list`, behind the dispatch's binds: the bytes it reaches
    /// from their host copies into the window's blocks and its V#s into the
    /// blocks behind its table entries. The cut follows (`crate::list`).
    pub(crate) fn record_in(self, list: &HostList) -> Cut {
        full(list);
        for c in &self.into {
            // SAFETY: an open list; both buffers live past its submission.
            unsafe {
                list.list
                    .CopyBufferRegion(&c.block, c.block_at, &c.copy, c.copy_at, c.len)
            };
        }
        for (block, at, bytes) in &self.slots {
            let Some((upload, offset, _, data)) = list.scratch_view(bytes.len() as u64) else {
                tracing::warn!("vk-bridge: no upload memory for a V#; the slot keeps what it had");
                continue;
            };
            // SAFETY: `bytes.len()` mapped bytes the list holds until its reset.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, bytes.len());
                list.list
                    .CopyBufferRegion(block, *at, &*upload, offset, bytes.len() as u64);
            }
        }
        list.note_gpu_work();
        full(list);
        Cut {
            run: self.run,
            back: self.back,
        }
    }
}

impl Cut {
    /// Records into `list`, the host list after the cut: what the dispatch
    /// may have written, from the window back into the host copies.
    pub(crate) fn record_back(&self, list: &HostList) {
        if self.back.is_empty() {
            return;
        }
        full(list);
        for c in &self.back {
            // SAFETY: an open list; both buffers live past its submission.
            unsafe {
                list.list
                    .CopyBufferRegion(&c.copy, c.copy_at, &c.block, c.block_at, c.len)
            };
        }
        list.note_gpu_work();
        full(list);
    }
}

/// The title list could not be cut (no host list for the part after): the
/// dispatch runs on D3D12 where it was bound, on `list`.
pub(crate) fn stays_here(list: &HostList, cut: &Cut) {
    let [x, y, z] = cut.run.groups;
    // SAFETY: an open list with the dispatch's binds recorded.
    unsafe { list.list.Dispatch(x, y, z) };
    list.note_gpu_work();
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::warn!(
            "vk-bridge: no host list after a cut; that dispatch ran on D3D12 (said once)"
        )
    });
}

/// Runs a dispatch on Vulkan behind what was sent to `queue` so far, before
/// what is sent next (`crate::host::Host::send_groups`). On a failure the
/// dispatch does not run: the copies back then return the bytes as they
/// went in, and the failure is logged.
pub(crate) fn run(queue: &ID3D12CommandQueue, run: &Run) {
    let Some(live) = live() else { return };
    let one = [(
        Arc::clone(&run.program),
        run.groups,
        run.user.clone(),
        run.heaps,
        0u64,
    )];
    times();
    if let Err(why) = live.run(queue, &one) {
        static FAILED: AtomicU64 = AtomicU64::new(0);
        if FAILED.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(%why, program = %run.program.id, "vk-bridge: a dispatch on Vulkan did not run");
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::descriptor::View;
    use crate::descriptor::host::{buffer_range, buffer_vsharp};
    use larp_vk_bridge::vsharp::format;

    /// A view of placed buffer memory at `address`: the resource words
    /// (dimension buffer), the view's ten words as D3D12 lays out a buffer
    /// view description, then the address in words 10 and 11.
    fn placed(
        unordered: bool,
        dxgi: u32,
        first: u64,
        count: u32,
        stride: u32,
        flags: u32,
        address: u64,
    ) -> View {
        let mut resource = [0u32; 14];
        resource[0] = 1;
        resource[4] = 1 << 20;
        let mut d = [0u32; 16];
        d[0] = dxgi;
        d[1] = 1; // D3D12_{SRV,UAV}_DIMENSION_BUFFER
        // The buffer member: at byte 16 of a shader resource view's
        // description (after the component mapping), at byte 8 of an
        // unordered access view's.
        let at = if unordered { 2 } else { 4 };
        d[at] = first as u32;
        d[at + 1] = (first >> 32) as u32;
        d[at + 2] = count;
        d[at + 3] = stride;
        d[if unordered { at + 6 } else { at + 4 }] = flags;
        d[10] = address as u32;
        d[11] = (address >> 32) as u32;
        View::Placed(unordered, resource, d)
    }

    /// The V# a view becomes reaches exactly the bytes the D3D12 path takes
    /// the view to read.
    #[test]
    fn buffer_views_become_console_vsharps_over_the_bytes_they_view() {
        let base = 0x12_3400_0000;
        let cases = [
            // Structured, 24-byte records from record 3.
            (
                placed(false, 0, 3, 10, 24, 0, base),
                24,
                10,
                format::R32_FLOAT,
            ),
            // Raw (R32_TYPELESS, flag RAW): bytes.
            (
                placed(false, 39, 4, 16, 0, 1, base),
                0,
                64,
                format::R32_FLOAT,
            ),
            // Typed R32G32B32A32_FLOAT unordered access: 16-byte elements.
            (
                placed(true, 2, 1, 8, 0, 0, base),
                16,
                8,
                format::R32G32B32A32_FLOAT,
            ),
            // Structured unordered access.
            (placed(true, 0, 0, 5, 12, 0, base), 12, 5, format::R32_FLOAT),
        ];
        for (k, (view, stride, records, fmt)) in cases.into_iter().enumerate() {
            let v = buffer_vsharp(&view).unwrap_or_else(|| panic!("case {k}"));
            assert_eq!(
                (v.stride, v.records, v.format),
                (stride, records, fmt),
                "case {k}"
            );
            let (at, len) = buffer_range(&view).unwrap();
            assert_eq!((v.reach().start, v.reach().len), (at, len), "case {k}");
        }
        let c = buffer_vsharp(&View::Constant(0x5000, 256)).unwrap();
        assert_eq!((c.base, c.stride, c.records), (0x5000, 0, 256));
        assert!(buffer_vsharp(&View::Sampler([0; 13])).is_none());
    }
}
