use super::layout::*;
use super::model::*;

/// A synthetic scene the cache learns: a 40 m ground plane, a 8x6x8 m box
/// and a wall, lit by three coloured point lights (inverse-square, cosine)
/// and a sky term, with albedo varying over space. Queries look along the
/// surface normal, as the irradiance cache's hit shading does for diffuse
/// surfaces. `switched` moves one light and turns another off.
fn radiance(p: [f32; 3], n: [f32; 3], switched: bool) -> [f32; 3] {
    let lights: [([f32; 3], [f32; 3]); 3] = if switched {
        [
            ([6.0, 5.0, -3.0], [0.0, 0.0, 0.0]),
            ([-8.0, 3.0, 5.0], [6.0, 10.0, 28.0]),
            ([-3.0, 7.0, -9.0], [30.0, 20.0, 6.0]),
        ]
    } else {
        [
            ([6.0, 5.0, -3.0], [30.0, 24.0, 18.0]),
            ([-8.0, 3.0, 5.0], [6.0, 10.0, 28.0]),
            ([1.0, 8.0, 9.0], [20.0, 8.0, 4.0]),
        ]
    };
    let albedo = [
        0.55 + 0.35 * (0.37 * p[0]).sin(),
        0.5 + 0.3 * (0.29 * p[2] + 1.0).sin(),
        0.45 + 0.3 * (0.23 * (p[0] + p[1])).cos(),
    ];
    let mut l = [0.0f32; 3];
    for (lp, li) in lights {
        let d = [lp[0] - p[0], lp[1] - p[1], lp[2] - p[2]];
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        let cos = ((n[0] * d[0] + n[1] * d[1] + n[2] * d[2]) / r2.sqrt()).max(0.0);
        for c in 0..3 {
            l[c] += li[c] * cos / (r2 + 1.0);
        }
    }
    let sky = 0.5 + 0.5 * n[1];
    [
        albedo[0] * l[0] + 0.10 * sky,
        albedo[1] * l[1] + 0.14 * sky,
        albedo[2] * l[2] + 0.30 * sky,
    ]
}

fn scene_sample(rng: &mut Pcg, switched: bool) -> Sample {
    let k = rng.unit();
    let (pos, dir) = if k < 0.6 {
        (
            [rng.range(-20.0, 20.0), 0.0, rng.range(-20.0, 20.0)],
            [0.0, 1.0, 0.0],
        )
    } else if k < 0.85 {
        let face = (rng.unit() * 5.0) as usize;
        let (u, v) = (rng.range(-4.0, 4.0), rng.range(0.0, 6.0));
        match face {
            0 => ([4.0, v, u], [1.0, 0.0, 0.0]),
            1 => ([-4.0, v, u], [-1.0, 0.0, 0.0]),
            2 => ([u, v, 4.0], [0.0, 0.0, 1.0]),
            3 => ([u, v, -4.0], [0.0, 0.0, -1.0]),
            _ => ([u, 6.0, rng.range(-4.0, 4.0)], [0.0, 1.0, 0.0]),
        }
    } else {
        (
            [rng.range(-20.0, 20.0), rng.range(0.0, 10.0), 12.0],
            [0.0, 0.0, -1.0],
        )
    };
    Sample {
        pos,
        dir,
        target: radiance(pos, dir, switched),
    }
}

fn samples(rng: &mut Pcg, n: usize, switched: bool) -> Vec<Sample> {
    (0..n).map(|_| scene_sample(rng, switched)).collect()
}

/// Relative L2 error of the cache's answers over `held` (sqrt of summed
/// squared error over summed squared target).
fn relative_l2(cache: &Cache, held: &[Sample]) -> f32 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for s in held {
        let y = cache.query(s.pos, s.dir);
        for c in 0..3 {
            num += f64::from(y[c] - s.target[c]).powi(2);
            den += f64::from(s.target[c]).powi(2);
        }
    }
    (num / den).sqrt() as f32
}

/// The tests' settings: the grid learns at 1e-1, the network at 1e-2.
fn adam() -> Adam {
    Adam {
        lr_mlp: 1e-2,
        lr_grid: 1e-1,
        ..Adam::default()
    }
}

/// Trains `frames` frames of `steps` steps of `batch` fresh samples each;
/// the held-out error after each frame.
fn train(
    cache: &mut Cache,
    rng: &mut Pcg,
    held: &[Sample],
    frames: usize,
    batch: usize,
    switched: bool,
) -> Vec<f32> {
    let adam = adam();
    (0..frames)
        .map(|_| {
            for _ in 0..4 {
                cache.train_step(&samples(rng, batch, switched), &adam);
            }
            relative_l2(cache, held)
        })
        .collect()
}

#[test]
fn layout_matches_the_shaders() {
    let header = include_str!("shaders/nrc_common.hlsli");
    let defined = |name: &str| -> f64 {
        let line = header
            .lines()
            .find(|l| l.split_whitespace().take(2).eq(["#define", name]))
            .unwrap_or_else(|| panic!("nrc_common.hlsli does not define {name}"));
        line.split_whitespace().nth(2).unwrap().parse().unwrap()
    };
    let expect = [
        ("NRC_LEVELS", LEVELS as f64),
        ("NRC_FEATURES", FEATURES as f64),
        ("NRC_TABLE_LOG2", TABLE_LOG2 as f64),
        ("NRC_TABLE", TABLE as f64),
        ("NRC_COARSEST", COARSEST as f64),
        ("NRC_SH", SH as f64),
        ("NRC_INPUT", INPUT as f64),
        ("NRC_HIDDEN", HIDDEN as f64),
        ("NRC_OUTPUT_ROWS", OUTPUT_ROWS as f64),
        ("NRC_LAYER0_AT", LAYER_AT[0] as f64),
        ("NRC_LAYER1_AT", LAYER_AT[1] as f64),
        ("NRC_LAYER2_AT", LAYER_AT[2] as f64),
        ("NRC_LAYER3_AT", LAYER_AT[3] as f64),
        ("NRC_MLP_PARAMS", MLP_PARAMS as f64),
        ("NRC_GRID_AT", GRID_AT as f64),
        ("NRC_GRID_PARAMS", GRID_PARAMS as f64),
        ("NRC_PARAMS", PARAMS as f64),
        ("NRC_TRAIN_GROUP", TRAIN_GROUP as f64),
        ("NRC_OPTIMIZE_GROUP", OPTIMIZE_GROUP as f64),
        ("NRC_QUERY_GROUP", QUERY_GROUP as f64),
        ("NRC_SAMPLE_BYTES", SAMPLE_BYTES as f64),
        ("NRC_QUERY_BYTES", QUERY_BYTES as f64),
        ("NRC_ANSWER_BYTES", ANSWER_BYTES as f64),
        ("NRC_LOSS_EPSILON", f64::from(LOSS_EPSILON)),
        ("NRC_GRID_GRAD_SCALE", GRID_GRAD_SCALE),
    ];
    for (name, value) in expect {
        assert_eq!(defined(name) as f32, value as f32, "{name}");
    }
    assert!(MLP_PARAMS.is_multiple_of(2), "the optimizer writes parameters in pairs");
    assert!(BATCH.is_multiple_of(TRAIN_GROUP));
}

#[test]
fn half_rounding_is_ieee_round_to_nearest_even() {
    for (x, want) in [
        (1.0f32, 1.0f32),
        (65504.0, 65504.0),
        (65520.0, f32::INFINITY),
        (-2.5, -2.5),
        (1.0 + 1.0 / 2048.0, 1.0),
        (1.0 + 3.0 / 2048.0, 1.0 + 2.0 / 1024.0),
        (5.960_464_5e-8, 5.960_464_5e-8),
        (2.0e-8, 0.0),
        (0.1, 0.099_975_586),
    ] {
        assert_eq!(f16_round(x), want, "{x}");
    }
    for bits in [0x0001u16, 0x03ff, 0x0400, 0x3c00, 0x7bff, 0xfbff, 0x8001] {
        assert_eq!(f32_to_half(half_to_f32(bits)), bits);
    }
}

/// The training pass's gradients against finite differences of the loss it
/// differentiates (the prediction's square under the error held at the
/// unperturbed value): per layer along the gradient, and for the grid's
/// largest entries one at a time.
#[test]
fn gradients_match_finite_differences() {
    let mut rng = Pcg::new(3);
    let mut cache = Cache::new(1);
    for _ in 0..2 {
        cache.train_step(&samples(&mut rng, 256, false), &adam());
    }
    let batch = samples(&mut rng, 64, false);
    let (_, mlp, grid) = cache.gradients(&batch);
    let held: Vec<[f32; 3]> = batch
        .iter()
        .map(|s| cache.forward(&cache.encode(s.pos, s.dir).input).out)
        .collect();
    let loss = |c: &Cache| -> f64 {
        let mut l = 0.0f64;
        for (s, y0) in batch.iter().zip(&held) {
            let y = c.forward(&c.encode(s.pos, s.dir).input).out;
            for k in 0..3 {
                l +=
                    f64::from(y[k] - s.target[k]).powi(2) / f64::from(y0[k] * y0[k] + LOSS_EPSILON);
            }
        }
        l / batch.len() as f64
    };
    for (l, &(rows, cols)) in LAYERS.iter().enumerate() {
        let at = LAYER_AT[l]..LAYER_AT[l] + rows * cols;
        let norm2: f64 = mlp[at.clone()].iter().map(|g| f64::from(*g).powi(2)).sum();
        assert!(norm2 > 0.0, "layer {l} has no gradient");
        let step = 0.1 / norm2.sqrt() as f32;
        let (mut up, mut down) = (cache.clone(), cache.clone());
        for p in at {
            up.half[p] += step * mlp[p];
            down.half[p] -= step * mlp[p];
        }
        let fd = (loss(&up) - loss(&down)) / (2.0 * f64::from(step));
        assert!(
            (fd / norm2 - 1.0).abs() < 0.05,
            "layer {l}: |g|^2 {norm2:e}, finite difference {fd:e}"
        );
    }
    let mut order: Vec<usize> = (0..grid.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(grid[i].abs()));
    for &q in order.iter().take(3) {
        let analytic = grid[q] as f64 / GRID_GRAD_SCALE;
        let (mut up, mut down) = (cache.clone(), cache.clone());
        up.half[GRID_AT + q] += 0.05;
        down.half[GRID_AT + q] -= 0.05;
        let fd = (loss(&up) - loss(&down)) / 0.1;
        assert!(
            (fd / analytic - 1.0).abs() < 0.05,
            "grid {q}: analytic {analytic:e}, finite difference {fd:e}"
        );
    }
}

/// The grid's gradient sums are integers, so they do not depend on the
/// order the training groups run in (the card's order is not fixed).
#[test]
fn grid_gradients_do_not_depend_on_group_order() {
    let mut rng = Pcg::new(5);
    let cache = Cache::new(2);
    let batch = samples(&mut rng, 4 * TRAIN_GROUP, false);
    let mut swapped = batch.clone();
    swapped.rotate_left(TRAIN_GROUP);
    let (_, _, a) = cache.gradients(&batch);
    let (_, _, b) = cache.gradients(&swapped);
    assert!(a.iter().any(|&g| g != 0));
    assert_eq!(a, b);
}

/// Three frames of training on a small batch lower the held-out error by a
/// quarter (a smoke check of the whole step; the first frame can raise it,
/// since the relative loss first fits the dark parts; the convergence test
/// is below).
#[test]
fn three_frames_of_training_lower_the_error() {
    let mut rng = Pcg::new(7);
    let held = samples(&mut rng, 512, false);
    let mut cache = Cache::new(1);
    let start = relative_l2(&cache, &held);
    let errors = train(&mut cache, &mut rng, &held, 3, 256, false);
    assert!(errors[2] < 0.75 * start, "{start} then {errors:?}");
}

/// From the first weights the cache learns the scene, and after the
/// lighting changes it learns the new lighting again within five frames.
/// Each frame trains four steps of 2,048 samples, an eighth of the card's
/// step (the card's 16,384 take too long on the CPU in a debug build; the
/// report gives the full-size numbers from a release build of this model).
/// Run with `--ignored` (about two minutes in a debug build).
#[test]
#[ignore = "slow in a debug build; run with --ignored"]
fn converges_and_adapts_to_a_lighting_change() {
    let mut rng = Pcg::new(7);
    let held = samples(&mut rng, 4096, false);
    let mut cache = Cache::new(1);
    let cold = train(&mut cache, &mut rng, &held, 20, 2048, false);
    eprintln!("cold start, relative L2 per frame: {cold:?}");
    assert!(cold[4] < 0.6 && cold[19] < 0.2, "{cold:?}");
    let mut moved = Pcg::new(7);
    let held = samples(&mut moved, 4096, true);
    let before = relative_l2(&cache, &held);
    let after = train(&mut cache, &mut rng, &held, 5, 2048, true);
    eprintln!("lights changed: relative L2 {before}, then per frame: {after:?}");
    assert!(before > 0.8, "the change should be large: {before}");
    assert!(after[2] < 0.35 && after[4] < 0.25, "{after:?}");
}

/// With `LARP_OPT_NRC` off nothing of the cache runs: the host's one call
/// into it is behind the switch, and the passes that run the title's work
/// do not name it.
#[test]
fn the_switch_gates_the_only_call() {
    let host = include_str!("../host.rs");
    let calls: Vec<usize> = host
        .match_indices("crate::nrc::")
        .map(|(at, _)| at)
        .collect();
    assert_eq!(calls.len(), 1, "host.rs calls into the cache once");
    let before = host[..calls[0]].lines().last().unwrap_or_default();
    let line_before = host[..calls[0]]
        .trim_end()
        .lines()
        .last()
        .unwrap_or_default();
    assert!(
        before.trim().is_empty() && line_before.trim() == "if crate::perf_flags::opt_nrc() {",
        "the call is the first statement under the switch: {line_before:?}"
    );
    for (name, source) in [
        ("draw.rs", include_str!("../draw.rs")),
        ("list.rs", include_str!("../list.rs")),
        ("indirect.rs", include_str!("../indirect.rs")),
        ("queue.rs", include_str!("../queue.rs")),
    ] {
        assert!(!source.contains("nrc::"), "{name} names the cache");
    }
}

/// The passes are DXIL that dxc compiled and validated when this crate was
/// built: a container whose hash the validator wrote, holding a Shader
/// Model 6.6 compute program.
#[test]
fn the_passes_are_validated_sm66_compute_dxil() {
    for (name, code) in super::gpu::dxil::ALL {
        assert!(
            code.len() > 64,
            "{name}: not compiled (no dxc at build time?)"
        );
        assert_eq!(&code[..4], b"DXBC", "{name}: not a DXIL container");
        assert!(
            code[4..20].iter().any(|&b| b != 0),
            "{name}: no validation hash"
        );
        let size = u32::from_le_bytes(code[24..28].try_into().unwrap()) as usize;
        assert_eq!(size, code.len(), "{name}: container size");
        let parts = u32::from_le_bytes(code[28..32].try_into().unwrap()) as usize;
        let program = (0..parts)
            .map(|i| u32::from_le_bytes(code[32 + 4 * i..36 + 4 * i].try_into().unwrap()) as usize)
            .find(|&at| &code[at..at + 4] == b"DXIL")
            .unwrap_or_else(|| panic!("{name}: no DXIL part"));
        let version = u32::from_le_bytes(code[program + 8..program + 12].try_into().unwrap());
        assert_eq!(
            version,
            (5 << 16) | (6 << 4) | 6,
            "{name}: compute, shader model 6.6"
        );
    }
}
