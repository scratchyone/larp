//! The Vulkan side of draw recording (feature `vulkan`, P3): [`VkSink`]
//! takes what `Sent` sends a host list (root arguments, draws and
//! dispatches, batched `ExecuteIndirect`s) onto a larp-rhi list through
//! `larp_rhi_rec::Recorder`, which keeps D3D12's list semantics. With the
//! feature off none of this is compiled and the D3D12 path is untouched.
//!
//! **Hooks** (the `pub(crate) fn`s under "Hooks" below) sit in front of each
//! D3D12 call of P3's functions in draw.rs, indirect.rs and list.rs, through
//! draw.rs's `vk!`. In a process on Vulkan (`host_handle::backend()`, one
//! backend per process) a hook records the call on the host list's Vulkan
//! list and returns true, and the D3D12 call is skipped; on D3D12 it returns
//! false at one load. The Vulkan list of a host list is attached to it by
//! [`HostList::id`] ([`attach`], by P1 where it makes its lists) until
//! `HostList.list` is a `host_handle::HostCmd`.
//! Translating the layer's objects (host buffers by address, render target
//! records, pipelines, root signatures, heaps, textures) is other lanes'
//! work, behind [`VkWorld`] ([`set_world`]); a translation it does not have
//! yet skips the call and counts it by [`Skip`] reason, logged every
//! [`REPORT_FRAMES`] frames.
// Hooks and the world are used only once a list is attached.
#![allow(dead_code)]

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use larp_rhi::Device;
use larp_rhi_rec::{Action, ParamKind, Point, PushLayout, RecordArg, Recorder, Resolve};
use windows::Win32::Graphics::Direct3D12::*;

use super::{Arg, RootSink};
use crate::host::{BatchArg, BatchKind, HostList};
use crate::pipeline::host::HostPipeline;

/// Root arguments the bound layout has no place for (a layout out of step
/// with the root signature): counted, never recorded.
pub(crate) static REFUSED: AtomicU64 = AtomicU64::new(0);

pub(crate) const fn action(kind: BatchKind) -> Action {
    match kind {
        BatchKind::DispatchMesh => Action::DispatchMesh,
        BatchKind::Dispatch => Action::Dispatch,
        BatchKind::Draw => Action::Draw,
        BatchKind::DrawIndexed => Action::DrawIndexed,
    }
}

pub(crate) const fn record_arg(a: BatchArg) -> RecordArg {
    match a {
        BatchArg::Constant { param, dest_offset, count } => RecordArg::Constant { param, dest_offset, count },
        BatchArg::Cbv { param } | BatchArg::Srv { param } | BatchArg::Uav { param } => RecordArg::View { param },
    }
}

/// A root signature's parameters as push layout kinds: the one function
/// both the pipeline lane (dxil-spirv's root-signature remap, V2) and this
/// recorder lay push data out with. `D3D12_ROOT_PARAMETER` and
/// `D3D12_ROOT_PARAMETER1` agree on the type and the constants' count.
pub(crate) fn param_kinds(params: &[D3D12_ROOT_PARAMETER1]) -> Vec<ParamKind> {
    params
        .iter()
        .map(|p| match p.ParameterType {
            D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => ParamKind::Table,
            // SAFETY: the union's member for this type.
            D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => ParamKind::Constants(unsafe { p.Anonymous.Constants.Num32BitValues }),
            _ => ParamKind::View,
        })
        .collect()
}

/// [`param_kinds`] packed from byte 0 of the push range.
pub(crate) fn push_layout(params: &[D3D12_ROOT_PARAMETER1]) -> Result<PushLayout, larp_rhi_rec::LayoutError> {
    PushLayout::packed(&param_kinds(params), 0, larp_rhi::PUSH_BYTES)
}

/// One host list's recording on Vulkan, as `Sent` drives it.
pub(crate) struct VkSink<'a, D: Device> {
    pub id: u64,
    pub seq: Cell<u64>,
    pub rec: RefCell<&'a mut Recorder<D>>,
    pub list: RefCell<&'a mut D::List>,
    pub resolve: &'a dyn Resolve,
}

const fn point(compute: bool) -> Point {
    if compute { Point::Compute } else { Point::Graphics }
}

impl<D: Device> RootSink for VkSink<'_, D> {
    fn sink_id(&self) -> u64 {
        self.id
    }

    fn inline_seq(&self) -> u64 {
        self.seq.get()
    }

    unsafe fn root_constants(&self, compute: bool, param: u32, words: &[u32], offset: u32) {
        if self.rec.borrow_mut().root_constants(point(compute), param, words, offset).is_err() {
            REFUSED.fetch_add(1, Ordering::Relaxed);
        }
    }

    unsafe fn root_argument(&self, compute: bool, param: u32, kind: Arg, value: u64) {
        let mut rec = self.rec.borrow_mut();
        let done = match kind {
            Arg::Table => rec.root_table(point(compute), param, value, self.resolve),
            Arg::Srv | Arg::RtasSrv | Arg::Cbv | Arg::Uav => rec.root_view(point(compute), param, value, self.resolve),
            Arg::Constants => unreachable!("constants use RootSink::root_constants"),
        };
        if done.is_err() {
            REFUSED.fetch_add(1, Ordering::Relaxed);
        }
    }

    unsafe fn action(&self, kind: BatchKind, args: &[u32; 5]) {
        let mut list = self.list.borrow_mut();
        self.rec.borrow_mut().action(&mut list, action(kind), args);
    }

    unsafe fn execute_batch(
        &self,
        _root: Option<&ID3D12RootSignature>,
        kind: BatchKind,
        args: &[BatchArg],
        stride: u32,
        count: u32,
        fill: &mut dyn FnMut(&mut [u8]),
    ) -> bool {
        let mut records = vec![0u8; stride as usize * count as usize];
        fill(&mut records);
        let args: Vec<RecordArg> = args.iter().map(|a| record_arg(*a)).collect();
        let mut list = self.list.borrow_mut();
        match self.rec.borrow_mut().execute_records(&mut list, action(kind), &args, stride, &records, self.resolve) {
            Ok(_) => true,
            Err(_) => {
                REFUSED.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }

    fn gpu_work(&self) {}

    fn breadcrumb(&self, _what: &dyn Fn() -> String) {}
}

// ---------------------------------------------------------------------------
// Attached lists, the world, and skip counters
// ---------------------------------------------------------------------------

/// The Vulkan device type the hooks record for.
pub(crate) type Dev = larp_rhi::vk::VkDevice;
type VkBuffer = <Dev as Device>::Buffer;
type VkTexture = <Dev as Device>::Texture;
type VkPipeline = <Dev as Device>::Pipeline;
type VkHeap = <Dev as Device>::DescriptorHeap;

/// A host list's Vulkan twin: its list and the D3D12 list state kept over it.
pub(crate) struct VkHostList {
    pub list: <Dev as Device>::List,
    pub rec: Recorder<Dev>,
}

static ATTACHED: AtomicUsize = AtomicUsize::new(0);

fn lists() -> &'static Mutex<HashMap<u64, VkHostList>> {
    static LISTS: OnceLock<Mutex<HashMap<u64, VkHostList>>> = OnceLock::new();
    LISTS.get_or_init(Default::default)
}

/// From now on, what host list `id` records is recorded into `vk` too
/// (open: `begin` called). For P1, where it makes and resets its lists.
pub(crate) fn attach(id: u64, vk: VkHostList) {
    if lists().lock().unwrap_or_else(|e| e.into_inner()).insert(id, vk).is_none() {
        ATTACHED.fetch_add(1, Ordering::Relaxed);
    }
}

/// Host list `id`'s twin, taken off it: closes an open render pass
/// (`Recorder::finish`); the caller ends and submits the list.
pub(crate) fn detach(id: u64) -> Option<VkHostList> {
    let mut vk = lists().lock().unwrap_or_else(|e| e.into_inner()).remove(&id)?;
    ATTACHED.fetch_sub(1, Ordering::Relaxed);
    let VkHostList { list, rec } = &mut vk;
    rec.finish(list);
    Some(vk)
}

/// The layer's objects as Vulkan ones: each lane implements its part (a
/// method left at its default makes the hooks that need it skip).
pub(crate) trait VkWorld: Send + Sync {
    /// P5: the host buffer at host GPU address `va` (a shadow, a scratch or
    /// an own buffer's `GetGPUVirtualAddress` + offset) and the offset in it.
    fn buffer(&self, _va: u64) -> Option<(&VkBuffer, u64)> {
        None
    }
    /// P5: a root view's host GPU address as a device address.
    fn address(&self, _va: u64) -> Option<u64> {
        None
    }
    /// P4: a host shader-visible GPU descriptor handle as a slot of the
    /// bound heap.
    fn table(&self, _handle: u64) -> Option<u32> {
        None
    }
    /// P4: the Vulkan heaps standing for host heaps (title heap addresses
    /// as `State::heaps` has them).
    fn heaps(&self, _heaps: [usize; 2]) -> Option<(&VkHeap, &VkHeap)> {
        None
    }
    /// P4/P6: a render target record as a view, with its size.
    fn target(&self, _record: &crate::descriptor::RtvRecord) -> Option<(larp_rhi::TextureView<'_, Dev>, u32, u32)> {
        None
    }
    /// P4/P6: a depth-stencil record as a view, its size, and whether it is read-only.
    fn depth(&self, _record: &crate::descriptor::RtvRecord) -> Option<(larp_rhi::TextureView<'_, Dev>, u32, u32, bool)> {
        None
    }
    /// P6: a title texture (`This`) as a view of `mip`/`layer` (resolves).
    fn texture(&self, _title: crate::object::This, _mip: u32, _layer: u32) -> Option<larp_rhi::TextureView<'_, Dev>> {
        None
    }
    /// P2/V2: a host pipeline as a Vulkan one.
    fn pipeline(&self, _p: &HostPipeline) -> Option<&VkPipeline> {
        None
    }
    /// V2: the push layout of a host pipeline's root signature
    /// ([`push_layout`] of its parameters; `larp-vkpipe::root`).
    fn layout(&self, _p: &HostPipeline) -> Option<PushLayout> {
        None
    }
}

static WORLD: OnceLock<Box<dyn VkWorld>> = OnceLock::new();

/// Sets the translations once, where the Vulkan device is made.
pub(crate) fn set_world(world: Box<dyn VkWorld>) {
    let _ = WORLD.set(world);
}

/// Why a hook recorded nothing on an attached list.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Skip {
    /// A host list with no Vulkan list attached (P1).
    NoList,
    NoWorld,
    Buffer,
    Address,
    Table,
    Heaps,
    Target,
    Depth,
    Texture,
    Pipeline,
    Layout,
    /// A root argument at a parameter the layout does not have.
    Param,
    /// A dispatch bounded by a count buffer (no vkCmdDispatchIndirectCount).
    DispatchCount,
    /// A title barrier (P1's barrier translation).
    Barrier,
    /// The indirect argument clamp's own passes (P10's SPIR-V).
    Clamp,
    /// SM 6.9 reordered rays (P7).
    Rays,
    /// The interface composite replays (hudless; V3/P8b).
    Interface,
}

const SKIPS: usize = Skip::Interface as usize + 1;
static SKIPPED: [AtomicU64; SKIPS] = [const { AtomicU64::new(0) }; SKIPS];

pub(crate) fn skip(why: Skip) {
    SKIPPED[why as usize].fetch_add(1, Ordering::Relaxed);
}

/// Frames between the skip lines.
pub(crate) const REPORT_FRAMES: u64 = 600;

fn report() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let frame = crate::frame::current();
    let last = LAST.load(Ordering::Relaxed);
    if frame < last + REPORT_FRAMES || LAST.compare_exchange(last, frame, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    const NAMES: [&str; SKIPS] = [
        "no list", "no world", "buffer", "address", "table", "heaps", "target", "depth", "texture", "pipeline", "layout", "param",
        "dispatch count", "barrier", "clamp", "rays", "interface",
    ];
    let line = NAMES
        .iter()
        .zip(&SKIPPED)
        .map(|(n, c)| (n, c.swap(0, Ordering::Relaxed)))
        .filter(|(_, c)| *c > 0)
        .map(|(n, c)| format!("{n} {c}"))
        .collect::<Vec<_>>()
        .join(", ");
    tracing::info!(
        "vulkan recording: {} lists attached; skipped in {REPORT_FRAMES} frames: {}",
        ATTACHED.load(Ordering::Relaxed),
        if line.is_empty() { "nothing" } else { line.as_str() }
    );
}

/// Whether this process records on Vulkan.
#[inline]
pub(crate) fn on_vk() -> bool {
    crate::host_handle::backend() == crate::host_handle::Backend::Vulkan
}

/// On Vulkan: runs `f` on host list `list`'s Vulkan list (counted when it
/// has none, or nothing translates yet) and returns true. On D3D12: false.
#[inline]
fn with(list: &HostList, f: impl FnOnce(&mut VkHostList, &dyn VkWorld)) -> bool {
    if !on_vk() {
        return false;
    }
    report();
    let mut lists = lists().lock().unwrap_or_else(|e| e.into_inner());
    let Some(vk) = lists.get_mut(&list.id()) else {
        skip(Skip::NoList);
        return true;
    };
    let Some(world) = WORLD.get() else {
        skip(Skip::NoWorld);
        return true;
    };
    f(vk, world.as_ref());
    true
}

/// The world's translations as `Recorder`'s.
struct Resolved<'a>(&'a dyn VkWorld);

impl Resolve for Resolved<'_> {
    fn view(&self, address: u64) -> u64 {
        self.0.address(address).unwrap_or_else(|| {
            skip(Skip::Address);
            0
        })
    }
    fn table(&self, handle: u64) -> u32 {
        self.0.table(handle).unwrap_or_else(|| {
            skip(Skip::Table);
            0
        })
    }
}

fn counted(r: Result<(), larp_rhi_rec::Unsupported>) {
    match r {
        Ok(()) => {}
        Err(larp_rhi_rec::Unsupported::DispatchCount) => skip(Skip::DispatchCount),
        Err(_) => skip(Skip::Param),
    }
}

// ---------------------------------------------------------------------------
// Hooks
// ---------------------------------------------------------------------------

/// `<HostList as RootSink>::root_constants`.
pub(crate) fn root_constants(list: &HostList, compute: bool, param: u32, words: &[u32], offset: u32) -> bool {
    with(list, |vk, _| counted(vk.rec.root_constants(point(compute), param, words, offset)))
}

/// `<HostList as RootSink>::root_argument`.
pub(super) fn root_argument(list: &HostList, compute: bool, param: u32, kind: Arg, value: u64) -> bool {
    with(list, |vk, w| {
        let r = Resolved(w);
        counted(match kind {
            Arg::Table => vk.rec.root_table(point(compute), param, value, &r),
            _ => vk.rec.root_view(point(compute), param, value, &r),
        })
    })
}

/// A draw or dispatch (`<HostList as RootSink>::action` and the direct ones).
pub(crate) fn act(list: &HostList, kind: BatchKind, args: &[u32; 5]) -> bool {
    with(list, |vk, _| vk.rec.action(&mut vk.list, action(kind), args))
}

/// `<HostList as RootSink>::execute_batch`: `fill` writes the records into
/// memory of our own, and they are recorded one by one.
pub(crate) fn execute_batch(list: &HostList, kind: BatchKind, args: &[BatchArg], stride: u32, count: u32, fill: &mut dyn FnMut(&mut [u8])) -> bool {
    with(list, |vk, w| {
        let mut records = vec![0u8; stride as usize * count as usize];
        fill(&mut records);
        let args: Vec<RecordArg> = args.iter().map(|a| record_arg(*a)).collect();
        if vk.rec.execute_records(&mut vk.list, action(kind), &args, stride, &records, &Resolved(w)).is_err() {
            skip(Skip::Param);
        }
    })
}

/// `Set{Compute,Graphics}RootSignature` (`State::bind`).
pub(crate) fn set_layout(list: &HostList, compute: bool, p: &HostPipeline) -> bool {
    with(list, |vk, w| match w.layout(p) {
        Some(l) => vk.rec.set_layout(point(compute), &l),
        None => skip(Skip::Layout),
    })
}

/// `SetPipelineState` (`State::bind`).
pub(crate) fn set_pipeline(list: &HostList, p: &HostPipeline) -> bool {
    with(list, |vk, w| match w.pipeline(p) {
        Some(pso) => vk.rec.set_pipeline(&mut vk.list, pso),
        None => skip(Skip::Pipeline),
    })
}

/// `SetDescriptorHeaps` (`State::bind`).
pub(crate) fn set_heaps(list: &HostList, heaps: [usize; 2]) -> bool {
    with(list, |vk, w| match w.heaps(heaps) {
        Some((res, smp)) => {
            use larp_rhi::CommandList;
            vk.list.set_descriptor_heaps(res, smp)
        }
        None => skip(Skip::Heaps),
    })
}

/// `OMSetRenderTargets` (`State::targets_viewed`, `State::set_again`):
/// the views in their slots (a target the world cannot name is left out,
/// counted).
pub(crate) fn targets(list: &HostList, colors: &[crate::descriptor::RtvRecord], depth: Option<&crate::descriptor::RtvRecord>) -> bool {
    with(list, |vk, w| {
        let (mut width, mut height) = (u32::MAX, u32::MAX);
        let mut views = Vec::with_capacity(colors.len());
        for r in colors {
            match w.target(r) {
                Some((view, wd, ht)) => {
                    (width, height) = (width.min(wd), height.min(ht));
                    views.push(larp_rhi_rec::Target { view });
                }
                None => skip(Skip::Target),
            }
        }
        let depth = depth.and_then(|r| match w.depth(r) {
            Some((view, wd, ht, read_only)) => {
                (width, height) = (width.min(wd), height.min(ht));
                Some(larp_rhi_rec::Depth { view, read_only })
            }
            None => {
                skip(Skip::Depth);
                None
            }
        });
        if width == u32::MAX {
            (width, height) = (0, 0);
        }
        // SAFETY: the world's textures live while the host's do, and the
        // list holds the host's until it is reset.
        unsafe { vk.rec.set_targets(&mut vk.list, &views, depth, width, height) };
    })
}

/// `IASetVertexBuffers` (`State::input_buffers`, `State::rectangles`).
pub(crate) fn vertex_buffers(list: &HostList, first: u32, views: &[D3D12_VERTEX_BUFFER_VIEW]) -> bool {
    with(list, |vk, w| {
        let mut bound = Vec::with_capacity(views.len());
        for v in views {
            match w.buffer(v.BufferLocation) {
                Some((buffer, offset)) => bound.push(larp_rhi::VertexBuffer {
                    buffer,
                    offset,
                    size: u64::from(v.SizeInBytes),
                    stride: v.StrideInBytes,
                }),
                // An empty slot (or one without a twin): D3D12 reads zeros.
                None => {
                    if v.BufferLocation != 0 {
                        skip(Skip::Buffer);
                    }
                    return;
                }
            }
        }
        vk.rec.set_vertex_buffers(&mut vk.list, first, &bound);
    })
}

/// `IASetIndexBuffer` (`State::input_buffers`).
pub(crate) fn index_buffer(list: &HostList, view: &D3D12_INDEX_BUFFER_VIEW) -> bool {
    with(list, |vk, w| match w.buffer(view.BufferLocation) {
        Some((buffer, offset)) => {
            let format = if view.Format.0 == 57 { larp_rhi::IndexFormat::U16 } else { larp_rhi::IndexFormat::U32 };
            vk.rec.set_index_buffer(&mut vk.list, buffer, offset, format)
        }
        None => skip(Skip::Buffer),
    })
}

/// `RSSetViewports` (the first one; larp sets one).
pub(crate) fn viewports(list: &HostList, v: &[D3D12_VIEWPORT]) -> bool {
    let Some(v) = v.first() else { return on_vk() };
    with(list, |vk, _| {
        vk.rec.set_viewport(
            &mut vk.list,
            larp_rhi::Viewport {
                x: v.TopLeftX,
                y: v.TopLeftY,
                width: v.Width,
                height: v.Height,
                min_depth: v.MinDepth,
                max_depth: v.MaxDepth,
            },
        )
    })
}

/// `RSSetScissorRects` (the first one).
pub(crate) fn scissors(list: &HostList, r: &[windows::Win32::Foundation::RECT]) -> bool {
    let Some(r) = r.first() else { return on_vk() };
    with(list, |vk, _| {
        vk.rec.set_scissor(
            &mut vk.list,
            larp_rhi::Rect {
                x: r.left,
                y: r.top,
                width: (r.right - r.left).max(0) as u32,
                height: (r.bottom - r.top).max(0) as u32,
            },
        )
    })
}

/// `OMSetBlendFactor` (`None`: D3D12's default, 1.0).
pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) -> bool {
    with(list, |vk, _| vk.rec.set_blend_factor(&mut vk.list, factor.copied().unwrap_or([1.0; 4])))
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) -> bool {
    with(list, |vk, _| vk.rec.set_stencil_ref(&mut vk.list, reference))
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) -> bool {
    with(list, |vk, _| vk.rec.set_depth_bounds(&mut vk.list, min, max))
}

/// `IASetPrimitiveTopology` with the host value (`D3D_PRIMITIVE_TOPOLOGY`).
pub(crate) fn topology(list: &HostList, host: u32) -> bool {
    with(list, |vk, _| {
        if let Some(p) = larp_rhi::Primitive::from_d3d(host) {
            vk.rec.set_topology(&mut vk.list, p);
        }
    })
}

/// The large-dispatch split of `State::dispatch_with`: each part with its
/// group base as a root constant, then the base back at 0.
pub(crate) fn dispatch_parts(list: &HostList, param: u32, dword: u32, [x, y, z]: [u32; 3]) -> bool {
    with(list, |vk, _| {
        let mut base = 0;
        while base < x {
            counted(vk.rec.root_constants(Point::Compute, param, &[base], dword));
            vk.rec.action(&mut vk.list, Action::Dispatch, &[(x - base).min(crate::indirect::PART), y, z, 0, 0]);
            base += crate::indirect::PART;
        }
        counted(vk.rec.root_constants(Point::Compute, param, &[0], dword));
    })
}

/// The title's `ExecuteIndirect` (`State::execute_indirect`) after the
/// clamp: `max` records of `stride` at `args` (a host GPU address), bounded
/// by the count at `count` when given. `kind` as the title's (0 draw, 1
/// indexed, 2 dispatch, 10 mesh).
pub(crate) fn execute_indirect(list: &HostList, kind: u32, stride: u32, max: u32, args: u64, count: Option<u64>) -> bool {
    with(list, |vk, w| {
        let action = match kind {
            0 => Action::Draw,
            1 => Action::DrawIndexed,
            2 => Action::Dispatch,
            _ => Action::DispatchMesh,
        };
        let Some((buffer, offset)) = w.buffer(args) else { return skip(Skip::Buffer) };
        let count = match count {
            Some(c) => match w.buffer(c) {
                Some((buffer, offset)) => Some(larp_rhi::IndirectCount { buffer, offset }),
                None => return skip(Skip::Buffer),
            },
            None => None,
        };
        counted(vk.rec.execute_indirect(&mut vk.list, action, buffer, offset, stride, max, count));
    })
}

/// The fallback split of a large indirect dispatch (`State::execute_indirect`):
/// `SPLIT` one-record parts at `at` (a host GPU address).
pub(crate) fn split_dispatch(list: &HostList, param: u32, dword: u32, at: u64) -> bool {
    with(list, |vk, w| {
        let Some((buffer, offset)) = w.buffer(at) else { return skip(Skip::Buffer) };
        counted(vk.rec.split_dispatch(
            &mut vk.list,
            param,
            dword,
            buffer,
            offset,
            crate::indirect::SPLIT,
            crate::indirect::PART,
            crate::indirect::PART_BYTES,
        ));
    })
}

/// A title barrier (`list.rs`): the pass closes; the barrier itself is P1's
/// translation (counted until it lands).
pub(crate) fn barrier(list: &HostList) -> bool {
    with(list, |vk, _| {
        vk.rec.outside_render(&mut vk.list);
        skip(Skip::Barrier);
    })
}

/// `ClearRenderTargetView` (`list.rs::clear_rtv`) of the view `record`.
pub(crate) fn clear_color(list: &HostList, record: &crate::descriptor::RtvRecord, color: [f32; 4], rects: &[windows::Win32::Foundation::RECT]) -> bool {
    with(list, |vk, w| match w.target(record) {
        Some((view, ..)) => {
            vk.rec.clear(&mut vk.list, view, larp_rhi::Layout::RenderTarget, larp_rhi::ClearValue::Float(color), &rects_of(rects))
        }
        None => skip(Skip::Target),
    })
}

/// `ClearDepthStencilView` (`list.rs::clear_dsv`) of the view `record`:
/// `flags` bit 0 depth, bit 1 stencil.
pub(crate) fn clear_depth(
    list: &HostList,
    record: &crate::descriptor::RtvRecord,
    flags: u32,
    depth: f32,
    stencil: u8,
    rects: &[windows::Win32::Foundation::RECT],
) -> bool {
    with(list, |vk, w| match w.depth(record) {
        Some((view, ..)) => {
            let value = larp_rhi::ClearValue::DepthStencil((flags & 1 != 0).then_some(depth), (flags & 2 != 0).then_some(stencil));
            vk.rec.clear(&mut vk.list, view, larp_rhi::Layout::DepthWrite, value, &rects_of(rects))
        }
        None => skip(Skip::Depth),
    })
}

/// `ResolveSubresource(Region)` (`list.rs::resolve`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve(
    list: &HostList,
    dst: crate::object::This,
    dst_sub: (u32, u32),
    src: crate::object::This,
    src_sub: (u32, u32),
    mode: larp_rhi::ResolveMode,
    rect: Option<windows::Win32::Foundation::RECT>,
) -> bool {
    with(list, |vk, w| match (w.texture(src, src_sub.0, src_sub.1), w.texture(dst, dst_sub.0, dst_sub.1)) {
        (Some(s), Some(d)) => {
            let rect = rect.map(|r| rects_of(&[r])[0]);
            vk.rec.resolve(&mut vk.list, s, d, mode, rect)
        }
        _ => skip(Skip::Texture),
    })
}

/// A call the twin cannot record yet, counted by `why`.
pub(crate) fn skipped(list: &HostList, why: Skip) -> bool {
    with(list, |_, _| skip(why))
}

fn rects_of(r: &[windows::Win32::Foundation::RECT]) -> Vec<larp_rhi::Rect> {
    r.iter()
        .map(|r| larp_rhi::Rect {
            x: r.left,
            y: r.top,
            width: (r.right - r.left).max(0) as u32,
            height: (r.bottom - r.top).max(0) as u32,
        })
        .collect()
}
