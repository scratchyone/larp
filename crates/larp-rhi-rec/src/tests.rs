//! Command order and state, checked call by call on the mock device.

use larp_rhi::{DepthLoad, IndirectCount, LoadOp, TextureView, Viewport};

use crate::mock::{Mock, MockList, Obj, Op};
use crate::*;

fn layout(p: &[ParamKind]) -> PushLayout {
    PushLayout::packed(p, 0, larp_rhi::PUSH_BYTES).unwrap()
}

fn rec() -> (Recorder<Mock>, MockList) {
    (Recorder::new(), MockList::default())
}

const VP: Viewport = Viewport { x: 0.0, y: 0.0, width: 64.0, height: 32.0, min_depth: 0.0, max_depth: 1.0 };

#[test]
fn each_bind_point_keeps_its_own_root_arguments() {
    let (mut r, mut l) = rec();
    let g = layout(&[ParamKind::Constants(2)]);
    let c = layout(&[ParamKind::View, ParamKind::Constants(2)]);
    r.set_layout(Point::Graphics, &g);
    r.set_layout(Point::Compute, &c);
    r.root_constants(Point::Graphics, 0, &[1, 2], 0).unwrap();
    r.root_view(Point::Compute, 0, 0x1_0000_0040, &Identity).unwrap();
    r.root_constants(Point::Compute, 1, &[7, 8], 0).unwrap();
    r.action(&mut l, Action::Dispatch, &[1, 1, 1, 0, 0]);
    r.set_viewport(&mut l, VP);
    r.action(&mut l, Action::Draw, &[3, 1, 0, 0, 0]);
    // One word of the compute constants changes: the whole block goes back,
    // as the graphics push overwrote the range.
    r.root_constants(Point::Compute, 1, &[9], 1).unwrap();
    r.action(&mut l, Action::Dispatch, &[2, 1, 1, 0, 0]);
    // And again only the changed word.
    r.root_constants(Point::Compute, 1, &[10], 0).unwrap();
    r.action(&mut l, Action::Dispatch, &[3, 1, 1, 0, 0]);
    assert_eq!(
        l.ops,
        [
            Op::Push(0, vec![0x40, 1, 7, 8]),
            Op::Dispatch(1, 1, 1),
            Op::Viewport(VP),
            Op::BeginRender { colors: vec![], depth: None, size: (64, 32) },
            Op::Push(0, vec![1, 2]),
            Op::Draw(3, 1, 0, 0),
            Op::EndRender,
            Op::Push(0, vec![0x40, 1, 7, 9]),
            Op::Dispatch(2, 1, 1),
            Op::Push(8, vec![10]),
            Op::Dispatch(3, 1, 1),
        ]
    );
}

#[test]
fn unchanged_arguments_push_nothing() {
    let (mut r, mut l) = rec();
    let c = layout(&[ParamKind::Constants(1)]);
    r.set_layout(Point::Compute, &c);
    r.root_constants(Point::Compute, 0, &[5], 0).unwrap();
    r.action(&mut l, Action::Dispatch, &[1, 1, 1, 0, 0]);
    r.action(&mut l, Action::Dispatch, &[1, 1, 1, 0, 0]);
    r.set_layout(Point::Compute, &c);
    r.action(&mut l, Action::Dispatch, &[1, 1, 1, 0, 0]);
    assert_eq!(l.ops, [Op::Push(0, vec![5]), Op::Dispatch(1, 1, 1), Op::Dispatch(1, 1, 1), Op::Dispatch(1, 1, 1)]);
    assert_eq!(r.stats.pushes, 1);
}

#[test]
fn arguments_outside_the_layout_are_refused() {
    let mut r: Recorder<Mock> = Recorder::new();
    let c = layout(&[ParamKind::Constants(2), ParamKind::Table]);
    r.set_layout(Point::Compute, &c);
    assert_eq!(r.root_constants(Point::Compute, 0, &[1, 2, 3], 0), Err(Unsupported::Param(0)));
    assert_eq!(r.root_view(Point::Compute, 1, 0, &Identity), Err(Unsupported::Param(1)));
    assert_eq!(r.root_table(Point::Compute, 2, 0, &Identity), Err(Unsupported::Param(2)));
    assert_eq!(r.root_constants(Point::Graphics, 0, &[1], 0), Err(Unsupported::Param(0)));
    assert!(r.root_table(Point::Compute, 1, 77, &Identity).is_ok());
}

#[test]
fn targets_open_a_pass_at_the_first_draw_and_close_before_a_dispatch() {
    let (mut r, mut l) = rec();
    let (rt0, rt1, ds) = (Obj(10), Obj(11), Obj(12));
    r.set_viewport(&mut l, VP);
    unsafe {
        r.set_targets(
            &mut l,
            &[Target { view: TextureView::target(&rt0, 0, 0) }, Target { view: TextureView::target(&rt1, 0, 0) }],
            Some(Depth { view: TextureView::target(&ds, 0, 0), read_only: true }),
            64,
            32,
        );
    }
    r.action(&mut l, Action::Draw, &[3, 1, 0, 0, 0]);
    // The same targets again keep the pass open.
    unsafe {
        r.set_targets(
            &mut l,
            &[Target { view: TextureView::target(&rt0, 0, 0) }, Target { view: TextureView::target(&rt1, 0, 0) }],
            Some(Depth { view: TextureView::target(&ds, 0, 0), read_only: true }),
            64,
            32,
        );
    }
    r.action(&mut l, Action::DrawIndexed, &[6, 2, 0, -3i32 as u32, 1]);
    r.action(&mut l, Action::Dispatch, &[1, 1, 1, 0, 0]);
    r.action(&mut l, Action::DispatchMesh, &[4, 1, 1, 0, 0]);
    // Other targets: the pass ends; the next draw opens one on them.
    unsafe { r.set_targets(&mut l, &[Target { view: TextureView::target(&rt1, 1, 2) }], None, 32, 16) };
    r.outside_render(&mut l);
    r.action(&mut l, Action::Draw, &[3, 1, 0, 0, 0]);
    r.finish(&mut l);
    let both = Op::BeginRender {
        colors: vec![(10, LoadOp::Load), (11, LoadOp::Load)],
        depth: Some((12, DepthLoad::Load, true)),
        size: (64, 32),
    };
    assert_eq!(
        l.ops,
        [
            Op::Viewport(VP),
            both.clone(),
            Op::Draw(3, 1, 0, 0),
            Op::DrawIndexed(6, 2, 0, -3, 1),
            Op::EndRender,
            Op::Dispatch(1, 1, 1),
            both,
            Op::Mesh(4, 1, 1),
            Op::EndRender,
            Op::BeginRender { colors: vec![(11, LoadOp::Load)], depth: None, size: (32, 16) },
            Op::Draw(3, 1, 0, 0),
            Op::EndRender,
        ]
    );
}

#[test]
fn clears_and_resolves_run_outside_the_pass_and_the_pass_reopens_with_load() {
    use larp_rhi::{ClearValue, Layout, Rect, ResolveMode};
    let (mut r, mut l) = rec();
    let (rt, ds, ms) = (Obj(1), Obj(2), Obj(4));
    unsafe { r.set_targets(&mut l, &[Target { view: TextureView::target(&rt, 0, 0) }], None, 8, 8) };
    r.action(&mut l, Action::Draw, &[3, 1, 0, 0, 0]);
    let rect = Rect { x: 0, y: 0, width: 4, height: 4 };
    r.clear(&mut l, TextureView::target(&rt, 0, 0), Layout::RenderTarget, ClearValue::Float([0.5; 4]), &[rect]);
    r.clear(&mut l, TextureView::target(&ds, 0, 0), Layout::DepthWrite, ClearValue::DepthStencil(Some(1.0), None), &[]);
    r.action(&mut l, Action::Draw, &[3, 1, 0, 0, 0]);
    r.resolve(&mut l, TextureView::target(&ms, 0, 0), TextureView::target(&rt, 0, 0), ResolveMode::Average, None);
    let open = Op::BeginRender { colors: vec![(1, LoadOp::Load)], depth: None, size: (8, 8) };
    assert_eq!(
        l.ops,
        [
            open.clone(),
            Op::Draw(3, 1, 0, 0),
            Op::EndRender,
            Op::Clear(1, ClearValue::Float([0.5; 4]), 1),
            Op::Clear(2, ClearValue::DepthStencil(Some(1.0), None), 0),
            open,
            Op::Draw(3, 1, 0, 0),
            Op::EndRender,
            Op::Resolve(4, 1),
        ]
    );
}

fn words(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|w| w.to_ne_bytes()).collect()
}

#[test]
fn cpu_records_run_one_by_one_with_their_arguments() {
    let (mut r, mut l) = rec();
    let g = layout(&[ParamKind::Constants(4), ParamKind::View]);
    r.set_layout(Point::Graphics, &g);
    r.set_viewport(&mut l, VP);
    // Invariant word 0 set before the batch.
    r.root_constants(Point::Graphics, 0, &[100], 0).unwrap();
    let args = [RecordArg::View { param: 1 }, RecordArg::Constant { param: 0, dest_offset: 1, count: 2 }];
    // 8 + 8 + 20 (indexed) = 36, padded to 40.
    let mut rec_bytes = Vec::new();
    for i in 0..3u32 {
        rec_bytes.extend(words(&[0x1000 * (i + 1), 0, i, i + 10, 6, 1, 3 * i, 0, 0, 0xdead]));
    }
    assert_eq!(r.execute_records(&mut l, Action::DrawIndexed, &args, 40, &rec_bytes, &Identity), Ok(3));
    // View at 0..8, constants at 8..24.
    assert_eq!(
        l.ops,
        [
            Op::Viewport(VP),
            Op::BeginRender { colors: vec![], depth: None, size: (64, 32) },
            Op::Push(0, vec![0x1000, 0, 100, 0, 10, 0]),
            Op::DrawIndexed(6, 1, 0, 0, 0),
            Op::Push(0, vec![0x2000, 0, 100, 1, 11]),
            Op::DrawIndexed(6, 1, 3, 0, 0),
            Op::Push(0, vec![0x3000, 0, 100, 2, 12]),
            Op::DrawIndexed(6, 1, 6, 0, 0),
        ]
    );
    assert_eq!(r.execute_records(&mut l, Action::DrawIndexed, &args, 32, &rec_bytes[..96], &Identity), Err(Unsupported::RecordSize));
}

#[test]
fn gpu_records_map_to_indirect_count_calls() {
    let (mut r, mut l) = rec();
    let (args, count) = (Obj(5), Obj(6));
    r.set_viewport(&mut l, VP);
    r.execute_indirect(&mut l, Action::Draw, &args, 16, 32, 8, None).unwrap();
    r.execute_indirect(&mut l, Action::DrawIndexed, &args, 0, 20, 4, Some(IndirectCount { buffer: &count, offset: 4 })).unwrap();
    r.execute_indirect(&mut l, Action::DispatchMesh, &args, 0, 12, 2, Some(IndirectCount { buffer: &count, offset: 0 })).unwrap();
    r.execute_indirect(&mut l, Action::Dispatch, &args, 64, 16, 2, None).unwrap();
    assert_eq!(
        r.execute_indirect(&mut l, Action::Dispatch, &args, 0, 12, 1, Some(IndirectCount { buffer: &count, offset: 0 })),
        Err(Unsupported::DispatchCount)
    );
    assert_eq!(
        l.ops,
        [
            Op::Viewport(VP),
            Op::BeginRender { colors: vec![], depth: None, size: (64, 32) },
            Op::DrawIndirect { indexed: false, buffer: 5, offset: 16, max: 8, stride: 32, count: None },
            Op::DrawIndirect { indexed: true, buffer: 5, offset: 0, max: 4, stride: 20, count: Some((6, 4)) },
            Op::MeshIndirect { buffer: 5, offset: 0, max: 2, stride: 12, count: Some((6, 0)) },
            Op::EndRender,
            Op::DispatchIndirect(5, 64),
            Op::DispatchIndirect(5, 80),
        ]
    );
}

#[test]
fn a_split_dispatch_runs_its_parts_with_their_group_base() {
    let (mut r, mut l) = rec();
    let c = layout(&[ParamKind::Constants(4)]);
    r.set_layout(Point::Compute, &c);
    r.root_constants(Point::Compute, 0, &[1, 2, 3, 4], 0).unwrap();
    let args = Obj(9);
    r.split_dispatch(&mut l, 0, 2, &args, 256, 3, 65_535, 16).unwrap();
    r.action(&mut l, Action::Dispatch, &[1, 1, 1, 0, 0]);
    assert_eq!(
        l.ops,
        [
            Op::Push(0, vec![1, 2, 0, 4]),
            Op::DispatchIndirect(9, 260),
            Op::Push(8, vec![65_535]),
            Op::DispatchIndirect(9, 276),
            Op::Push(8, vec![131_070]),
            Op::DispatchIndirect(9, 292),
            Op::Push(8, vec![0]),
            Op::Dispatch(1, 1, 1),
        ]
    );
}

#[test]
fn draw_state_passes_through_in_order() {
    let (mut r, mut l) = rec();
    let (vb0, vb1) = (Obj(1), Obj(2));
    r.set_vertex_buffers(
        &mut l,
        0,
        &[
            larp_rhi::VertexBuffer { buffer: &vb0, offset: 16, size: 64, stride: 16 },
            larp_rhi::VertexBuffer { buffer: &vb1, offset: 0, size: 32, stride: 8 },
        ],
    );
    r.set_topology(&mut l, larp_rhi::Primitive::TriangleStrip);
    r.set_stencil_ref(&mut l, 0x80);
    r.set_blend_factor(&mut l, [0.25; 4]);
    r.set_depth_bounds(&mut l, 0.1, 0.9);
    assert_eq!(
        l.ops,
        [
            Op::VertexBuffers(0, vec![(1, 16, 64, 16), (2, 0, 32, 8)]),
            Op::Primitive(larp_rhi::Primitive::TriangleStrip),
            Op::StencilRef(0x80),
            Op::BlendFactor([0.25; 4]),
            Op::DepthBounds(0.1, 0.9),
        ]
    );
}

#[test]
fn records_with_an_argument_outside_the_layout_record_nothing() {
    let (mut r, mut l) = rec();
    r.set_layout(Point::Compute, &layout(&[ParamKind::Constants(1)]));
    let args = [RecordArg::Constant { param: 0, dest_offset: 0, count: 1 }, RecordArg::View { param: 0 }];
    let bytes = words(&[1, 0, 0, 1, 1, 1]);
    assert_eq!(r.execute_records(&mut l, Action::Dispatch, &args, 24, &bytes, &Identity), Err(Unsupported::Param(0)));
    let args = [RecordArg::Constant { param: 0, dest_offset: 1, count: 1 }];
    assert_eq!(r.execute_records(&mut l, Action::Dispatch, &args, 16, &bytes[..16], &Identity), Err(Unsupported::Param(0)));
    assert!(l.ops.is_empty());
}

#[test]
fn another_shading_rate_image_closes_the_pass() {
    let (mut r, mut l) = rec();
    let (rt, vrs) = (Obj(1), Obj(3));
    unsafe {
        r.set_targets(&mut l, &[Target { view: TextureView::target(&rt, 0, 0) }], None, 8, 8);
        r.action(&mut l, Action::Draw, &[3, 1, 0, 0, 0]);
        r.set_shading_rate_image(&mut l, None);
        r.action(&mut l, Action::Draw, &[3, 1, 0, 0, 0]);
        r.set_shading_rate_image(&mut l, Some(&vrs));
        r.action(&mut l, Action::Draw, &[3, 1, 0, 0, 0]);
    }
    let open = Op::BeginRender { colors: vec![(1, LoadOp::Load)], depth: None, size: (8, 8) };
    assert_eq!(
        l.ops,
        [open.clone(), Op::Draw(3, 1, 0, 0), Op::Draw(3, 1, 0, 0), Op::EndRender, open, Op::Draw(3, 1, 0, 0)]
    );
}
