//! A device whose lists record their calls as [`Op`]s, for checking command
//! order and state without a GPU.

use larp_rhi::*;

#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    Pipeline(u32),
    Push(u32, Vec<u32>),
    BeginRender { colors: Vec<(u32, LoadOp)>, depth: Option<(u32, DepthLoad, bool)>, size: (u32, u32) },
    EndRender,
    Viewport(Viewport),
    Dispatch(u32, u32, u32),
    DispatchIndirect(u32, u64),
    Draw(u32, u32, u32, u32),
    DrawIndexed(u32, u32, u32, i32, u32),
    DrawIndirect { indexed: bool, buffer: u32, offset: u64, max: u32, stride: u32, count: Option<(u32, u64)> },
    Mesh(u32, u32, u32),
    MeshIndirect { buffer: u32, offset: u64, max: u32, stride: u32, count: Option<(u32, u64)> },
    VertexBuffers(u32, Vec<(u32, u64, u64, u32)>),
    Primitive(Primitive),
    StencilRef(u32),
    BlendFactor([f32; 4]),
    DepthBounds(f32, f32),
    Clear(u32, ClearValue, usize),
    Resolve(u32, u32),
    Other(&'static str),
}

pub struct Mock;
/// Objects are their number.
pub struct Obj(pub u32);
#[derive(Default)]
pub struct MockList {
    pub ops: Vec<Op>,
}

impl Device for Mock {
    type Buffer = Obj;
    type Texture = Obj;
    type Heap = Obj;
    type Timeline = Obj;
    type Pipeline = Obj;
    type DescriptorHeap = Obj;
    type QueryPool = Obj;
    type List = MockList;

    fn backend(&self) -> &'static str {
        "mock"
    }
    fn caps(&self) -> &Caps {
        unimplemented!()
    }
    fn create_heap(&self, _: &HeapDesc) -> Result<Obj> {
        unimplemented!()
    }
    fn buffer_footprint(&self, _: &BufferDesc) -> (u64, u64) {
        unimplemented!()
    }
    fn texture_footprint(&self, _: &TextureDesc) -> (u64, u64) {
        unimplemented!()
    }
    fn create_buffer(&self, _: &BufferDesc, _: Placement<'_, Obj>) -> Result<Obj> {
        unimplemented!()
    }
    fn create_texture(&self, _: &TextureDesc, _: Placement<'_, Obj>) -> Result<Obj> {
        unimplemented!()
    }
    fn device_address(&self, _: &Obj) -> u64 {
        unimplemented!()
    }
    fn mapped(&self, _: &Obj) -> Option<*mut u8> {
        unimplemented!()
    }
    fn create_descriptor_heap(&self, _: DescriptorHeapKind, _: u32) -> Result<Obj> {
        unimplemented!()
    }
    fn write_descriptor(&self, _: &Obj, _: u32, _: View<'_, Self>) {
        unimplemented!()
    }
    fn create_compute_pipeline(&self, _: &ComputeDesc<'_>) -> Result<Obj> {
        unimplemented!()
    }
    fn create_graphics_pipeline(&self, _: &GraphicsDesc<'_>) -> Result<Obj> {
        unimplemented!()
    }
    fn create_timeline(&self, _: u64) -> Result<Obj> {
        unimplemented!()
    }
    fn timeline_value(&self, _: &Obj) -> u64 {
        unimplemented!()
    }
    fn wait_timeline(&self, _: &Obj, _: u64, _: u32) -> Result<bool> {
        unimplemented!()
    }
    fn signal_timeline(&self, _: &Obj, _: u64) -> Result<()> {
        unimplemented!()
    }
    fn create_query_pool(&self, _: QueryKind, _: u32) -> Result<Obj> {
        unimplemented!()
    }
    fn reset_queries_host(&self, _: &Obj, _: u32, _: u32) {
        unimplemented!()
    }
    fn calibrate(&self, _: QueueKind) -> Option<(u64, u64)> {
        unimplemented!()
    }
    fn create_list(&self, _: QueueKind) -> Result<MockList> {
        Ok(MockList::default())
    }
    fn submit(&self, _: QueueKind, _: &[&MockList], _: &[(&Obj, u64)], _: &[(&Obj, u64)]) -> Result<()> {
        unimplemented!()
    }
    fn bind_sparse(&self, _: QueueKind, _: &Obj, _: &[SparseBind<'_, Obj>], _: &[(&Obj, u64)], _: &[(&Obj, u64)]) -> Result<()> {
        unimplemented!()
    }
    fn wait_idle(&self) -> Result<()> {
        unimplemented!()
    }
}

fn count(c: Option<IndirectCount<'_, Mock>>) -> Option<(u32, u64)> {
    c.map(|c| (c.buffer.0, c.offset))
}

impl CommandList<Mock> for MockList {
    fn begin(&mut self) -> Result<()> {
        self.ops.clear();
        Ok(())
    }
    fn end(&mut self) -> Result<()> {
        Ok(())
    }
    fn barriers(&mut self, _: &[GlobalBarrier], _: &[BufferBarrier<'_, Mock>], _: &[TextureBarrier<'_, Mock>]) {
        self.ops.push(Op::Other("barriers"));
    }
    fn copy_buffer(&mut self, _: &Obj, _: u64, _: &Obj, _: u64, _: u64) {
        self.ops.push(Op::Other("copy"));
    }
    fn copy_buffer_to_texture(&mut self, _: &Obj, _: BufferLayout, _: &Obj, _: TexRegion) {
        self.ops.push(Op::Other("copy"));
    }
    fn copy_texture_to_buffer(&mut self, _: &Obj, _: TexRegion, _: &Obj, _: BufferLayout) {
        self.ops.push(Op::Other("copy"));
    }
    fn copy_texture(&mut self, _: &Obj, _: TexRegion, _: &Obj, _: TexRegion) {
        self.ops.push(Op::Other("copy"));
    }
    fn set_descriptor_heaps(&mut self, _: &Obj, _: &Obj) {
        self.ops.push(Op::Other("heaps"));
    }
    fn set_pipeline(&mut self, p: &Obj) {
        self.ops.push(Op::Pipeline(p.0));
    }
    fn push(&mut self, offset: u32, data: &[u32]) {
        self.ops.push(Op::Push(offset, data.to_vec()));
    }
    fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.ops.push(Op::Dispatch(x, y, z));
    }
    fn dispatch_indirect(&mut self, args: &Obj, offset: u64) {
        self.ops.push(Op::DispatchIndirect(args.0, offset));
    }
    fn clear_texture(&mut self, v: TextureView<'_, Mock>, _: Layout, value: ClearValue, rects: &[Rect]) {
        self.ops.push(Op::Clear(v.texture.0, value, rects.len()));
    }
    fn resolve_texture(&mut self, s: TextureView<'_, Mock>, d: TextureView<'_, Mock>, _: ResolveMode, _: Option<Rect>) {
        self.ops.push(Op::Resolve(s.texture.0, d.texture.0));
    }
    fn begin_render(&mut self, d: &RenderDesc<'_, Mock>) {
        self.ops.push(Op::BeginRender {
            colors: d.colors.iter().map(|c| (c.view.texture.0, c.load)).collect(),
            depth: d.depth.as_ref().map(|z| (z.view.texture.0, z.load, z.read_only)),
            size: (d.width, d.height),
        });
    }
    fn end_render(&mut self) {
        self.ops.push(Op::EndRender);
    }
    fn set_viewport(&mut self, v: Viewport) {
        self.ops.push(Op::Viewport(v));
    }
    fn set_scissor(&mut self, _: Rect) {
        self.ops.push(Op::Other("scissor"));
    }
    fn set_index_buffer(&mut self, _: &Obj, _: u64, _: IndexFormat) {
        self.ops.push(Op::Other("index"));
    }
    fn draw(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.ops.push(Op::Draw(a, b, c, d));
    }
    fn draw_indexed(&mut self, a: u32, b: u32, c: u32, d: i32, e: u32) {
        self.ops.push(Op::DrawIndexed(a, b, c, d, e));
    }
    fn draw_indirect(&mut self, _: &Obj, _: u64, _: u32) {
        unimplemented!()
    }
    fn draw_indexed_indirect(&mut self, _: &Obj, _: u64, _: u32) {
        unimplemented!()
    }
    fn draw_indirect_count(&mut self, a: &Obj, offset: u64, max: u32, stride: u32, c: Option<IndirectCount<'_, Mock>>) {
        self.ops.push(Op::DrawIndirect { indexed: false, buffer: a.0, offset, max, stride, count: count(c) });
    }
    fn draw_indexed_indirect_count(&mut self, a: &Obj, offset: u64, max: u32, stride: u32, c: Option<IndirectCount<'_, Mock>>) {
        self.ops.push(Op::DrawIndirect { indexed: true, buffer: a.0, offset, max, stride, count: count(c) });
    }
    fn draw_mesh(&mut self, x: u32, y: u32, z: u32) {
        self.ops.push(Op::Mesh(x, y, z));
    }
    fn draw_mesh_indirect_count(&mut self, a: &Obj, offset: u64, max: u32, stride: u32, c: Option<IndirectCount<'_, Mock>>) {
        self.ops.push(Op::MeshIndirect { buffer: a.0, offset, max, stride, count: count(c) });
    }
    fn set_vertex_buffers(&mut self, first: u32, v: &[VertexBuffer<'_, Mock>]) {
        self.ops.push(Op::VertexBuffers(first, v.iter().map(|v| (v.buffer.0, v.offset, v.size, v.stride)).collect()));
    }
    fn set_primitive(&mut self, p: Primitive) {
        self.ops.push(Op::Primitive(p));
    }
    fn set_stencil_ref(&mut self, r: u32) {
        self.ops.push(Op::StencilRef(r));
    }
    fn set_blend_factor(&mut self, f: [f32; 4]) {
        self.ops.push(Op::BlendFactor(f));
    }
    fn set_depth_bounds(&mut self, a: f32, b: f32) {
        self.ops.push(Op::DepthBounds(a, b));
    }
    fn set_shading_rate(&mut self, _: ShadingRate, _: [ShadingCombiner; 2]) {
        self.ops.push(Op::Other("shading rate"));
    }
    fn reset_queries(&mut self, _: &Obj, _: u32, _: u32) {}
    fn timestamp(&mut self, _: &Obj, _: u32) {}
    fn resolve_queries(&mut self, _: &Obj, _: u32, _: u32, _: &Obj, _: u64) {}
    fn begin_marker(&mut self, _: &str) {}
    fn end_marker(&mut self) {}
}
