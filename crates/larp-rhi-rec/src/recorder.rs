//! [`Recorder`]: the D3D12 list semantics `larp-gpu`'s draw code relies on,
//! on top of a larp-rhi `CommandList`.
//!
//! What it keeps the same as host D3D12:
//! - **Root arguments per bind point.** D3D12 keeps graphics and compute
//!   root arguments apart; larp-rhi pipelines share one push range. Each
//!   bind point has its own block, and the block of the bind point a draw
//!   or dispatch uses is in the push range when it runs: whole after the
//!   other bind point pushed, else only the words that changed.
//! - **Order.** Every call is recorded where the layer made it; nothing is
//!   reordered, merged or dropped. A `ExecuteIndirect` of CPU-written
//!   records is recorded as its records one after another (root arguments,
//!   then the action), which is what the signature means.
//! - **Render targets.** D3D12 has no render passes. Bound targets open a
//!   dynamic-rendering pass at the first draw and close it at anything that
//!   may not run inside one: a dispatch, a clear, another set of targets,
//!   or the caller's [`Recorder::outside_render`] before a barrier or copy.

use larp_rhi::{
    CommandList, DepthLoad, DepthTarget, Device, IndirectCount, LoadOp, Primitive, RenderDesc, RenderTarget, VertexBuffer,
    Viewport,
};

use crate::layout::{ParamKind, PushLayout};

/// A D3D12 bind point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Point {
    Graphics = 0,
    Compute = 1,
}

/// A draw or dispatch, as `larp-gpu`'s `host::BatchKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Action {
    DispatchMesh,
    Dispatch,
    Draw,
    DrawIndexed,
}

impl Action {
    /// Dwords of its arguments (D3D12's and Vulkan's indirect records alike).
    pub const fn words(self) -> usize {
        match self {
            Action::DispatchMesh | Action::Dispatch => 3,
            Action::Draw => 4,
            Action::DrawIndexed => 5,
        }
    }

    pub const fn point(self) -> Point {
        match self {
            Action::Dispatch => Point::Compute,
            _ => Point::Graphics,
        }
    }
}

/// One varying root argument of a command signature, as `larp-gpu`'s
/// `host::BatchArg` (CBV, SRV and UAV are all a view here).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RecordArg {
    Constant { param: u32, dest_offset: u32, count: u32 },
    View { param: u32 },
}

impl RecordArg {
    pub const fn bytes(self) -> usize {
        match self {
            RecordArg::Constant { count, .. } => 4 * count as usize,
            RecordArg::View { .. } => 8,
        }
    }
}

/// Host values to push values.
pub trait Resolve {
    /// A root view's host address as a device address (identity when the
    /// memory lane gives the layer device addresses already).
    fn view(&self, address: u64) -> u64 {
        address
    }
    /// A descriptor table's host GPU handle as a slot of the bound heap.
    fn table(&self, handle: u64) -> u32;
}

/// Values are already device addresses and heap slots.
pub struct Identity;

impl Resolve for Identity {
    fn table(&self, handle: u64) -> u32 {
        handle as u32
    }
}

/// Something D3D12 records that this backend cannot record exactly yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unsupported {
    /// An indirect dispatch bounded by a count buffer: Vulkan has no
    /// `vkCmdDispatchIndirectCount`. Needs VK_EXT_device_generated_commands
    /// or a clamp that zeroes records past the count.
    DispatchCount,
    /// Clearing only depth, or only stencil, of a depth-stencil format
    /// (`larp_rhi::DepthLoad::Clear` clears both).
    PartialDepthStencilClear,
    /// A root argument at a parameter the bound layout does not have, or
    /// of another kind.
    Param(u32),
    /// Records of a size the arguments do not fill.
    RecordSize,
}

const BLOCK_WORDS: usize = 64;

struct Block {
    layout: Option<PushLayout>,
    words: [u32; BLOCK_WORDS],
    /// Words changed since this block was last pushed (empty: start > end).
    dirty: (usize, usize),
}

impl Default for Block {
    fn default() -> Self {
        Block { layout: None, words: [0; BLOCK_WORDS], dirty: (usize::MAX, 0) }
    }
}

impl Block {
    fn write(&mut self, at_byte: u32, words: &[u32]) {
        let at = at_byte as usize / 4;
        self.words[at..at + words.len()].copy_from_slice(words);
        self.dirty = (self.dirty.0.min(at), self.dirty.1.max(at + words.len()));
    }

    fn end_words(&self) -> usize {
        self.layout.as_ref().map_or(0, |l| l.end() as usize / 4).max(self.dirty.1)
    }
}

struct Attach<D: Device> {
    texture: *const D::Texture,
    mip: u32,
    layer: u32,
}

impl<D: Device> PartialEq for Attach<D> {
    fn eq(&self, o: &Self) -> bool {
        std::ptr::eq(self.texture, o.texture) && self.mip == o.mip && self.layer == o.layer
    }
}

struct Targets<D: Device> {
    colors: Vec<Attach<D>>,
    depth: Option<(Attach<D>, bool)>,
    width: u32,
    height: u32,
}

impl<D: Device> PartialEq for Targets<D> {
    fn eq(&self, o: &Self) -> bool {
        self.colors == o.colors
            && self.depth.as_ref().map(|(a, r)| (a, *r)) == o.depth.as_ref().map(|(a, r)| (a, *r))
            && (self.width, self.height) == (o.width, o.height)
    }
}

/// A color target (`OMSetRenderTargets`' views resolved to textures).
pub struct Target<'a, D: Device> {
    pub texture: &'a D::Texture,
    pub mip: u32,
    pub layer: u32,
}

/// The depth-stencil target; `read_only` for a read-only DSV.
pub struct Depth<'a, D: Device> {
    pub texture: &'a D::Texture,
    pub mip: u32,
    pub layer: u32,
    pub read_only: bool,
}

/// Counts of what was recorded (for the record-cost comparison).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub pushes: u64,
    pub pushed_words: u64,
    pub passes: u64,
    pub actions: u64,
    pub indirect: u64,
    pub unrolled_records: u64,
}

/// D3D12 list state over one larp-rhi list. One per host list, reset with
/// it ([`Recorder::reset`]).
pub struct Recorder<D: Device> {
    blocks: [Block; 2],
    /// The bind point whose block the push range holds (but for its dirty words).
    pushed: Option<Point>,
    targets: Option<Targets<D>>,
    open: bool,
    viewport: Option<Viewport>,
    /// `RSSetShadingRateImage`: on Vulkan an attachment of the pass.
    shading_rate: Option<*const D::Texture>,
    pub stats: Stats,
}

impl<D: Device> Default for Recorder<D> {
    fn default() -> Self {
        Self::new()
    }
}

impl<D: Device> Recorder<D> {
    pub fn new() -> Self {
        Recorder {
            blocks: [Block::default(), Block::default()],
            pushed: None,
            targets: None,
            open: false,
            viewport: None,
            shading_rate: None,
            stats: Stats::default(),
        }
    }

    /// The list was reset: nothing is bound or pushed.
    pub fn reset(&mut self) {
        self.blocks = [Block::default(), Block::default()];
        self.pushed = None;
        self.targets = None;
        self.open = false;
        self.viewport = None;
        self.shading_rate = None;
    }

    /// `RSSetShadingRateImage`: another image (or none) closes an open
    /// pass; the next draw opens one with it.
    ///
    /// # Safety
    /// As [`Recorder::set_targets`].
    pub unsafe fn set_shading_rate_image(&mut self, list: &mut D::List, image: Option<&D::Texture>) {
        let image = image.map(std::ptr::from_ref);
        if image == self.shading_rate {
            return;
        }
        self.outside_render(list);
        self.shading_rate = image;
    }

    /// `Set{Graphics,Compute}RootSignature`: a new layout leaves every
    /// argument of the bind point unset (D3D12: undefined); the same one
    /// keeps them, as D3D12 does.
    pub fn set_layout(&mut self, point: Point, layout: &PushLayout) {
        let b = &mut self.blocks[point as usize];
        if b.layout.as_ref() == Some(layout) {
            return;
        }
        b.layout = Some(layout.clone());
        b.words = [0; BLOCK_WORDS];
        b.dirty = (0, b.end_words());
    }

    /// `SetPipelineState`.
    pub fn set_pipeline(&mut self, list: &mut D::List, pipeline: &D::Pipeline) {
        list.set_pipeline(pipeline);
    }

    /// Words at a fixed byte offset of the bind point's block, outside any
    /// root parameter (V1's window base and heap addresses).
    pub fn set_words(&mut self, point: Point, at_byte: u32, words: &[u32]) {
        self.blocks[point as usize].write(at_byte, words);
    }

    fn param(&self, point: Point, param: u32) -> Result<(ParamKind, u32), Unsupported> {
        let l = self.blocks[point as usize].layout.as_ref().ok_or(Unsupported::Param(param))?;
        Ok((l.kind(param).ok_or(Unsupported::Param(param))?, l.offset(param).ok_or(Unsupported::Param(param))?))
    }

    /// `Set*Root32BitConstants(param, words.len(), words, dest_offset)`.
    pub fn root_constants(&mut self, point: Point, param: u32, words: &[u32], dest_offset: u32) -> Result<(), Unsupported> {
        match self.param(point, param)? {
            (ParamKind::Constants(n), at) if dest_offset as usize + words.len() <= n as usize => {
                self.blocks[point as usize].write(at + 4 * dest_offset, words);
                Ok(())
            }
            _ => Err(Unsupported::Param(param)),
        }
    }

    /// `Set*RootConstantBufferView` / `ShaderResourceView` / `UnorderedAccessView`.
    pub fn root_view(&mut self, point: Point, param: u32, address: u64, r: &(impl Resolve + ?Sized)) -> Result<(), Unsupported> {
        match self.param(point, param)? {
            (ParamKind::View, at) => {
                let a = r.view(address);
                self.blocks[point as usize].write(at, &[a as u32, (a >> 32) as u32]);
                Ok(())
            }
            _ => Err(Unsupported::Param(param)),
        }
    }

    /// `Set*RootDescriptorTable`.
    pub fn root_table(&mut self, point: Point, param: u32, handle: u64, r: &(impl Resolve + ?Sized)) -> Result<(), Unsupported> {
        match self.param(point, param)? {
            (ParamKind::Table, at) => {
                self.blocks[point as usize].write(at, &[r.table(handle)]);
                Ok(())
            }
            _ => Err(Unsupported::Param(param)),
        }
    }

    /// Makes the push range hold `point`'s block.
    fn sync_push(&mut self, list: &mut D::List, point: Point) {
        let b = &mut self.blocks[point as usize];
        let end = b.end_words().min(larp_rhi::PUSH_BYTES as usize / 4);
        let (from, to) = if self.pushed == Some(point) { (b.dirty.0, b.dirty.1.min(end)) } else { (0, end) };
        if from < to {
            list.push(4 * from as u32, &b.words[from..to]);
            self.stats.pushes += 1;
            self.stats.pushed_words += (to - from) as u64;
        }
        b.dirty = (usize::MAX, 0);
        self.pushed = Some(point);
    }

    /// `OMSetRenderTargets`. The same targets again keep an open pass.
    ///
    /// # Safety
    /// The textures outlive the list's recording (as D3D12's views must).
    pub unsafe fn set_targets(
        &mut self,
        list: &mut D::List,
        colors: &[Target<'_, D>],
        depth: Option<Depth<'_, D>>,
        width: u32,
        height: u32,
    ) {
        let t = Targets {
            colors: colors.iter().map(|c| Attach { texture: c.texture, mip: c.mip, layer: c.layer }).collect(),
            depth: depth.map(|d| (Attach { texture: d.texture, mip: d.mip, layer: d.layer }, d.read_only)),
            width,
            height,
        };
        if self.targets.as_ref() == Some(&t) {
            return;
        }
        self.outside_render(list);
        self.targets = Some(t);
    }

    /// Closes the open pass, if any: call before anything Vulkan does not
    /// allow inside one (barriers, copies, clears, resolves, a list's end).
    pub fn outside_render(&mut self, list: &mut D::List) {
        if self.open {
            list.end_render();
            self.open = false;
        }
    }

    fn inside_render(&mut self, list: &mut D::List) {
        if self.open {
            return;
        }
        let (w, h) = self.viewport.map_or((1, 1), |v| ((v.x + v.width).ceil() as u32, (v.y + v.height).ceil() as u32));
        let empty = Targets { colors: Vec::new(), depth: None, width: w.max(1), height: h.max(1) };
        let t = self.targets.as_ref().unwrap_or(&empty);
        // SAFETY: `set_targets`' caller keeps the textures alive.
        let colors: Vec<RenderTarget<'_, D>> = t
            .colors
            .iter()
            .map(|c| RenderTarget { texture: unsafe { &*c.texture }, mip: c.mip, layer: c.layer, load: LoadOp::Load, store: true })
            .collect();
        let depth = t.depth.as_ref().map(|(d, read_only)| DepthTarget {
            texture: unsafe { &*d.texture },
            mip: d.mip,
            layer: d.layer,
            load: DepthLoad::Load,
            store: !read_only,
            read_only: *read_only,
        });
        // SAFETY: as the targets.
        let shading_rate_image = self.shading_rate.map(|t| unsafe { &*t });
        list.begin_render(&RenderDesc { colors: &colors, depth, width: t.width, height: t.height, shading_rate_image });
        self.open = true;
        self.stats.passes += 1;
    }

    /// `ClearRenderTargetView` of a whole view.
    ///
    /// # Safety
    /// As [`Recorder::set_targets`].
    pub unsafe fn clear_color(&mut self, list: &mut D::List, target: Target<'_, D>, width: u32, height: u32, color: [f32; 4]) {
        self.outside_render(list);
        let colors = [RenderTarget { texture: target.texture, mip: target.mip, layer: target.layer, load: LoadOp::Clear(color), store: true }];
        list.begin_render(&RenderDesc { colors: &colors, depth: None, width, height, shading_rate_image: None });
        list.end_render();
        self.stats.passes += 1;
    }

    /// `ClearDepthStencilView` of a whole view: `depth` and `stencil` are
    /// what the flags clear.
    ///
    /// # Safety
    /// As [`Recorder::set_targets`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn clear_depth(
        &mut self,
        list: &mut D::List,
        target: Depth<'_, D>,
        width: u32,
        height: u32,
        has_stencil: bool,
        depth: Option<f32>,
        stencil: Option<u8>,
    ) -> Result<(), Unsupported> {
        let (z, s) = match (has_stencil, depth, stencil) {
            (_, None, None) | (false, None, Some(_)) => return Ok(()),
            (true, Some(z), Some(s)) => (z, s),
            (false, Some(z), _) => (z, 0),
            (true, _, _) => return Err(Unsupported::PartialDepthStencilClear),
        };
        self.outside_render(list);
        let depth = DepthTarget {
            texture: target.texture,
            mip: target.mip,
            layer: target.layer,
            load: DepthLoad::Clear(z, s),
            store: true,
            read_only: false,
        };
        list.begin_render(&RenderDesc { colors: &[], depth: Some(depth), width, height, shading_rate_image: None });
        list.end_render();
        self.stats.passes += 1;
        Ok(())
    }

    /// `RSSetViewports` (the first viewport).
    pub fn set_viewport(&mut self, list: &mut D::List, v: Viewport) {
        self.viewport = Some(v);
        list.set_viewport(v);
    }

    pub fn set_scissor(&mut self, list: &mut D::List, r: larp_rhi::Rect) {
        list.set_scissor(r);
    }

    pub fn set_index_buffer(&mut self, list: &mut D::List, buffer: &D::Buffer, offset: u64, format: larp_rhi::IndexFormat) {
        list.set_index_buffer(buffer, offset, format);
    }

    pub fn set_vertex_buffers(&mut self, list: &mut D::List, first: u32, views: &[VertexBuffer<'_, D>]) {
        list.set_vertex_buffers(first, views);
    }

    pub fn set_topology(&mut self, list: &mut D::List, t: Primitive) {
        list.set_primitive(t);
    }

    pub fn set_stencil_ref(&mut self, list: &mut D::List, r: u32) {
        list.set_stencil_ref(r);
    }

    pub fn set_blend_factor(&mut self, list: &mut D::List, f: [f32; 4]) {
        list.set_blend_factor(f);
    }

    pub fn set_depth_bounds(&mut self, list: &mut D::List, min: f32, max: f32) {
        list.set_depth_bounds(min, max);
    }

    /// `RSSetShadingRate`.
    pub fn set_shading_rate(&mut self, list: &mut D::List, rate: larp_rhi::ShadingRate, combiners: [larp_rhi::ShadingCombiner; 2]) {
        list.set_shading_rate(rate, combiners);
    }

    fn before(&mut self, list: &mut D::List, point: Point) {
        match point {
            Point::Graphics => self.inside_render(list),
            Point::Compute => self.outside_render(list),
        }
        self.sync_push(list, point);
    }

    /// `DispatchMesh` / `Dispatch` / `DrawInstanced` / `DrawIndexedInstanced`
    /// with the first `kind.words()` of `a`.
    pub fn action(&mut self, list: &mut D::List, kind: Action, a: &[u32; 5]) {
        self.before(list, kind.point());
        self.stats.actions += 1;
        match kind {
            Action::DispatchMesh => list.draw_mesh(a[0], a[1], a[2]),
            Action::Dispatch => list.dispatch(a[0], a[1], a[2]),
            Action::Draw => list.draw(a[0], a[1], a[2], a[3]),
            Action::DrawIndexed => list.draw_indexed(a[0], a[1], a[2], a[3] as i32, a[4]),
        }
    }

    /// `ExecuteIndirect` of CPU-written `records` (`stride` bytes each:
    /// `args` in order, then the action's arguments) under a signature that
    /// changes root arguments: recorded record by record. Returns the
    /// records recorded.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_records(
        &mut self,
        list: &mut D::List,
        kind: Action,
        args: &[RecordArg],
        stride: u32,
        records: &[u8],
        r: &(impl Resolve + ?Sized),
    ) -> Result<usize, Unsupported> {
        let stride = stride as usize;
        let used = args.iter().map(|a| a.bytes()).sum::<usize>() + 4 * kind.words();
        if stride < used || stride % 4 != 0 || records.len() % stride != 0 {
            return Err(Unsupported::RecordSize);
        }
        let point = kind.point();
        // Every argument must have its place before any record is recorded:
        // a refusal leaves nothing half recorded.
        for arg in args {
            match (*arg, self.param(point, match *arg { RecordArg::Constant { param, .. } | RecordArg::View { param } => param })?) {
                (RecordArg::Constant { dest_offset, count, .. }, (ParamKind::Constants(n), _)) if dest_offset + count <= n => {}
                (RecordArg::View { .. }, (ParamKind::View, _)) => {}
                (RecordArg::Constant { param, .. } | RecordArg::View { param }, _) => return Err(Unsupported::Param(param)),
            }
        }
        let word = |b: &[u8], at: usize| u32::from_ne_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
        for rec in records.chunks_exact(stride) {
            let mut at = 0;
            for arg in args {
                match *arg {
                    RecordArg::Constant { param, dest_offset, count } => {
                        let w: Vec<u32> = (0..count as usize).map(|i| word(rec, at + 4 * i)).collect();
                        self.root_constants(point, param, &w, dest_offset)?;
                    }
                    RecordArg::View { param } => {
                        let a = u64::from(word(rec, at)) | u64::from(word(rec, at + 4)) << 32;
                        self.root_view(point, param, a, r)?;
                    }
                }
                at += arg.bytes();
            }
            let mut a = [0u32; 5];
            for (i, w) in a.iter_mut().take(kind.words()).enumerate() {
                *w = word(rec, at + 4 * i);
            }
            self.action(list, kind, &a);
            self.stats.unrolled_records += 1;
        }
        Ok(records.len() / stride)
    }

    /// `ExecuteIndirect` of GPU-written records under a signature with the
    /// action alone: `max` records of `stride` bytes from `offset`, bounded
    /// by `count` when given.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_indirect(
        &mut self,
        list: &mut D::List,
        kind: Action,
        args: &D::Buffer,
        offset: u64,
        stride: u32,
        max: u32,
        count: Option<IndirectCount<'_, D>>,
    ) -> Result<(), Unsupported> {
        if kind == Action::Dispatch && count.is_some() {
            return Err(Unsupported::DispatchCount);
        }
        self.before(list, kind.point());
        self.stats.indirect += 1;
        match kind {
            Action::Draw => list.draw_indirect_count(args, offset, max, stride, count),
            Action::DrawIndexed => list.draw_indexed_indirect_count(args, offset, max, stride, count),
            Action::DispatchMesh => list.draw_mesh_indirect_count(args, offset, max, stride, count),
            Action::Dispatch => {
                for i in 0..max {
                    list.dispatch_indirect(args, offset + u64::from(i) * u64::from(stride));
                }
            }
        }
        Ok(())
    }

    /// A dispatch split in `parts` records of `part_bytes` (a group-base
    /// dword, then the dispatch's three), the group base taken from the
    /// constant at `param` word `dword` (`larp-gpu`'s fallback for
    /// `indirect::split_signature`): each part with its base as a root
    /// constant, then the base back at 0.
    #[allow(clippy::too_many_arguments)]
    pub fn split_dispatch(
        &mut self,
        list: &mut D::List,
        param: u32,
        dword: u32,
        args: &D::Buffer,
        at: u64,
        parts: u32,
        part_groups: u32,
        part_bytes: u64,
    ) -> Result<(), Unsupported> {
        for part in 0..parts {
            self.root_constants(Point::Compute, param, &[part * part_groups], dword)?;
            self.before(list, Point::Compute);
            self.stats.indirect += 1;
            list.dispatch_indirect(args, at + u64::from(part) * part_bytes + 4);
        }
        self.root_constants(Point::Compute, param, &[0], dword)
    }

    /// Before the list's `end`.
    pub fn finish(&mut self, list: &mut D::List) {
        self.outside_render(list);
    }
}
