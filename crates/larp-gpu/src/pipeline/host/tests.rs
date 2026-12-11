use std::cell::{Cell, RefCell};

use windows::Win32::Foundation::{E_ABORT, E_INVALIDARG};

use super::{Fallback, GraphicsState, with_rect_fallback};

/// A state with one input element per record: `[semantic_index, format,
/// input_slot, aligned_byte_offset, input_slot_class, instance_data_step_rate]`.
fn state_with(fields: &[[u32; 6]]) -> GraphicsState {
    let names: Vec<_> = fields
        .iter()
        .map(|f| std::ffi::CString::new(format!("SEM{}", f[0])).unwrap())
        .collect();
    let mut graphics = GraphicsState::default();
    graphics.set_input_layout(names, fields.iter().copied());
    graphics
}

const PER_VERTEX: u32 = 0;

#[test]
fn elements_keeps_the_offsets_of_valid_records() {
    // A 4-byte format at offset 16, then an appended 4-byte element: the
    // offsets the pre-fix code produced must be the ones it still produces.
    let graphics = state_with(&[
        [0, 41, 0, 16, PER_VERTEX, 0],
        [1, 41, 0, u32::MAX, PER_VERTEX, 0],
    ]);
    let elements = graphics.elements();
    assert_eq!(elements.len(), 2);
    assert_eq!(elements[0].offset, 16);
    assert_eq!(elements[1].offset, 20);
    assert_eq!(elements[0].slot, 0);
    assert_eq!(elements[1].slot, 0);
}

#[test]
fn elements_saturates_the_running_offset_near_u32_max() {
    // A record with AlignedByteOffset = u32::MAX - 1 and a 4-byte format,
    // then an appended element: pre-fix the running offset panicked in
    // debug and wrapped to 2 in release, so the appended element read
    // offset 2; it must now saturate at u32::MAX.
    let graphics = state_with(&[
        [0, 41, 0, u32::MAX - 1, PER_VERTEX, 0],
        [1, 41, 0, u32::MAX, PER_VERTEX, 0],
    ]);
    let elements = graphics.elements();
    assert_eq!(elements.len(), 2);
    assert_eq!(elements[0].offset, u32::MAX - 1);
    assert_eq!(elements[1].offset, u32::MAX);
}

/// What a creation does: made, refused by the host, or passed over
/// because its blob is on disk (`super::super::blobs::unless_on_disk`).
#[derive(Clone, Copy)]
enum Outcome {
    Made,
    Refused,
    PassedOver,
}

/// Runs [`with_rect_fallback`] with creations that end as `outcomes`, in
/// order; returns how it ended, the stages asked for, and the retries.
fn run(gs: bool, outcomes: &[Outcome]) -> (Fallback<u32>, Vec<bool>, u32) {
    // Like `super::super::blobs::passed_over`: about the last creation.
    let passed = Cell::new(false);
    let asked = RefCell::new(Vec::new());
    let retries = Cell::new(0);
    let made = with_rect_fallback(
        gs,
        |with_gs| {
            let mut asked = asked.borrow_mut();
            let outcome = outcomes[asked.len()];
            asked.push(with_gs);
            passed.set(matches!(outcome, Outcome::PassedOver));
            match outcome {
                Outcome::Made => Ok(7),
                Outcome::Refused => Err(E_INVALIDARG.into()),
                Outcome::PassedOver => Err(E_ABORT.into()),
            }
        },
        || passed.get(),
        || retries.set(retries.get() + 1),
    );
    (made, asked.into_inner(), retries.get())
}

#[test]
fn the_fallback_without_the_geometry_stage_passed_over_is_not_refused() {
    // The geometry stage refused, the pipeline without it on disk: a warm
    // start, nothing for the host to refuse.
    let (made, asked, retries) = run(true, &[Outcome::Refused, Outcome::PassedOver]);
    assert!(matches!(made, Fallback::PassedOver), "{made:?}");
    assert_eq!(asked, [true, false]);
    assert_eq!(retries, 1);
}

#[test]
fn a_pipeline_passed_over_with_the_geometry_stage_is_not_tried_without_it() {
    let (made, asked, retries) = run(true, &[Outcome::PassedOver]);
    assert!(matches!(made, Fallback::PassedOver), "{made:?}");
    assert_eq!(asked, [true]);
    assert_eq!(retries, 0);
}

#[test]
fn a_geometry_stage_the_host_refuses_falls_back_without_it() {
    let (made, asked, retries) = run(true, &[Outcome::Refused, Outcome::Made]);
    assert!(matches!(made, Fallback::Made(7, false)), "{made:?}");
    assert_eq!(asked, [true, false]);
    assert_eq!(retries, 1);
}

#[test]
fn refused_with_and_without_the_geometry_stage_is_refused() {
    let (made, asked, _) = run(true, &[Outcome::Refused, Outcome::Refused]);
    assert!(
        matches!(made, Fallback::Refused(ref e) if e.code() == E_INVALIDARG),
        "{made:?}"
    );
    assert_eq!(asked, [true, false]);
}

#[test]
fn a_pipeline_made_with_the_geometry_stage_keeps_it() {
    let (made, asked, retries) = run(true, &[Outcome::Made]);
    assert!(matches!(made, Fallback::Made(7, true)), "{made:?}");
    assert_eq!(asked, [true]);
    assert_eq!(retries, 0);
}

#[test]
fn without_a_geometry_stage_a_refusal_is_not_retried() {
    let (made, asked, retries) = run(false, &[Outcome::Refused]);
    assert!(matches!(made, Fallback::Refused(_)), "{made:?}");
    assert_eq!(asked, [false]);
    assert_eq!(retries, 0);
    let (made, ..) = run(false, &[Outcome::PassedOver]);
    assert!(matches!(made, Fallback::PassedOver), "{made:?}");
}

mod under {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R16_FLOAT,
    };

    use super::super::{GraphicsState, under_blend};
    use super::state_with;

    /// What D3D12's output merger makes of one target's blend: `src`
    /// (the pixel shader's first output), `src1` (its second) over
    /// `dest`, colour channels.
    fn merged(
        rt: &D3D12_RENDER_TARGET_BLEND_DESC,
        src: [f32; 4],
        src1: [f32; 4],
        dest: [f32; 3],
    ) -> [f32; 3] {
        let factor = |f: D3D12_BLEND, c: usize| match f {
            D3D12_BLEND_ZERO => 0.0,
            D3D12_BLEND_ONE => 1.0,
            D3D12_BLEND_SRC_ALPHA => src[3],
            D3D12_BLEND_INV_SRC_ALPHA => 1.0 - src[3],
            D3D12_BLEND_SRC1_ALPHA => src1[3],
            D3D12_BLEND_INV_SRC1_ALPHA => 1.0 - src1[3],
            D3D12_BLEND_SRC_COLOR => src[c],
            D3D12_BLEND_INV_SRC_COLOR => 1.0 - src[c],
            D3D12_BLEND_DEST_COLOR => dest[c],
            other => panic!("factor {other:?} not modelled"),
        };
        [0, 1, 2].map(|c| {
            let (s, d) = (
                src[c] * factor(rt.SrcBlend, c),
                dest[c] * factor(rt.DestBlend, c),
            );
            match rt.BlendOp {
                D3D12_BLEND_OP_ADD => s + d,
                D3D12_BLEND_OP_SUBTRACT => s - d,
                D3D12_BLEND_OP_REV_SUBTRACT => d - s,
                other => panic!("operation {other:?} not modelled"),
            }
        })
    }

    fn title(src: D3D12_BLEND, dest: D3D12_BLEND, op: D3D12_BLEND_OP) -> D3D12_BLEND_DESC {
        let rt = D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: true.into(),
            SrcBlend: src,
            DestBlend: dest,
            BlendOp: op,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        D3D12_BLEND_DESC {
            RenderTarget: [rt; 8],
            ..Default::default()
        }
    }

    const SOURCES: [[f32; 4]; 6] = [
        [0.0, 0.0, 0.0, 0.0],
        [0.9, 0.9, 0.9, 1.0],
        [0.3, 0.2, 0.1, 0.5],
        [0.02, 0.4, 0.7, 0.125],
        [0.25, 0.0, 0.5, 0.999],
        [1.5, 2.0, 0.0, 0.03],
    ];

    /// The pipeline's draw over white less its draw over black (what the
    /// interface's alpha was read from with two replays) is what the
    /// variant draws over one in one replay, for every blend it takes.
    #[test]
    fn one_replay_over_one_is_the_replays_over_white_less_over_black() {
        let blends = [
            (
                D3D12_BLEND_ONE,
                D3D12_BLEND_INV_SRC_ALPHA,
                D3D12_BLEND_OP_ADD,
            ),
            (
                D3D12_BLEND_SRC_ALPHA,
                D3D12_BLEND_INV_SRC_ALPHA,
                D3D12_BLEND_OP_ADD,
            ),
            (
                D3D12_BLEND_ONE,
                D3D12_BLEND_INV_SRC1_ALPHA,
                D3D12_BLEND_OP_ADD,
            ),
            (D3D12_BLEND_ONE, D3D12_BLEND_ONE, D3D12_BLEND_OP_ADD),
            (
                D3D12_BLEND_SRC_ALPHA,
                D3D12_BLEND_SRC_ALPHA,
                D3D12_BLEND_OP_REV_SUBTRACT,
            ),
        ];
        for (src, dest, op) in blends {
            let blend = title(src, dest, op);
            let ours = under_blend(&blend, 1)
                .unwrap_or_else(|| panic!("{src:?} {dest:?} {op:?} is taken"));
            assert_eq!(
                ours.RenderTarget[0].RenderTargetWriteMask,
                D3D12_COLOR_WRITE_ENABLE_RED.0 as u8
            );
            for s in SOURCES {
                let s1 = [s[3], s[2], s[1], 1.0 - s[0].min(1.0)];
                let white = merged(&blend.RenderTarget[0], s, s1, [1.0; 3]);
                let black = merged(&blend.RenderTarget[0], s, s1, [0.0; 3]);
                let under = merged(&ours.RenderTarget[0], s, s1, [1.0; 3])[0];
                for c in 0..3 {
                    assert!(
                        (white[c] - black[c] - under).abs() < 1e-6,
                        "{src:?} {dest:?} {op:?} {s:?} channel {c}"
                    );
                }
            }
        }
    }

    #[test]
    fn blends_whose_under_is_no_number_of_the_source_alone_are_not_taken() {
        let add = D3D12_BLEND_OP_ADD;
        assert!(under_blend(&title(D3D12_BLEND_ONE, D3D12_BLEND_DEST_COLOR, add), 1).is_none());
        assert!(under_blend(&title(D3D12_BLEND_ONE, D3D12_BLEND_INV_DEST_ALPHA, add), 1).is_none());
        assert!(under_blend(&title(D3D12_BLEND_ONE, D3D12_BLEND_INV_SRC_COLOR, add), 1).is_none());
        assert!(
            under_blend(
                &title(
                    D3D12_BLEND_ONE,
                    D3D12_BLEND_INV_SRC_ALPHA,
                    D3D12_BLEND_OP_SUBTRACT
                ),
                1
            )
            .is_none()
        );
        assert!(
            under_blend(
                &title(
                    D3D12_BLEND_ONE,
                    D3D12_BLEND_INV_SRC_ALPHA,
                    D3D12_BLEND_OP_MAX
                ),
                1
            )
            .is_none()
        );
        assert!(under_blend(&title(D3D12_BLEND_ONE, D3D12_BLEND_INV_SRC_ALPHA, add), 2).is_none());
        let mut off = title(D3D12_BLEND_ONE, D3D12_BLEND_INV_SRC_ALPHA, add);
        off.RenderTarget[0].BlendEnable = false.into();
        assert!(under_blend(&off, 1).is_none());
        let mut logic = title(D3D12_BLEND_ONE, D3D12_BLEND_INV_SRC_ALPHA, add);
        logic.RenderTarget[0].LogicOpEnable = true.into();
        assert!(under_blend(&logic, 1).is_none());
    }

    #[test]
    fn the_variant_changes_only_its_blend_and_target() {
        let mut graphics = state_with(&[[0, 41, 0, 16, 0, 0]]);
        graphics.blend = title(
            D3D12_BLEND_ONE,
            D3D12_BLEND_INV_SRC_ALPHA,
            D3D12_BLEND_OP_ADD,
        );
        graphics.targets.NumRenderTargets = 1;
        graphics.targets.RTFormats[0] = DXGI_FORMAT_R11G11B10_FLOAT;
        graphics.depth.DepthEnable = false.into();
        let ours: GraphicsState = graphics
            .under_variant(DXGI_FORMAT_R16_FLOAT)
            .expect("taken");
        assert_eq!(ours.targets.NumRenderTargets, 1);
        assert_eq!(ours.targets.RTFormats[0], DXGI_FORMAT_R16_FLOAT);
        assert_eq!(ours.blend.RenderTarget[0].SrcBlend, D3D12_BLEND_ZERO);
        assert_eq!(
            ours.blend.RenderTarget[0].DestBlend,
            D3D12_BLEND_INV_SRC_ALPHA
        );
        assert_eq!(ours.depth.DepthEnable, graphics.depth.DepthEnable);
        assert_eq!(ours.rasterizer.CullMode, graphics.rasterizer.CullMode);
        assert_eq!(ours.topology, graphics.topology);
        assert_eq!(ours.inputs.len(), 1);
        // Its input names are its own, not the base's.
        assert_ne!(
            ours.inputs[0].SemanticName.0,
            graphics.inputs[0].SemanticName.0
        );
        // SAFETY: the name points into `ours.names`, alive here.
        assert_eq!(
            unsafe { ours.inputs[0].SemanticName.to_string() }.unwrap(),
            "SEM0"
        );
        assert_ne!(ours.describe(), graphics.describe());
        let mut many = graphics;
        many.samples.Count = 4;
        assert!(many.under_variant(DXGI_FORMAT_R16_FLOAT).is_none());
    }
}
