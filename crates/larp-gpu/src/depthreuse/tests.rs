use super::*;

/// A small deterministic generator (xorshift64*).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, self.below(i + 1));
        }
    }
}

/// The depth formats the model stores.
#[derive(Clone, Copy, Debug)]
enum Format {
    F32,
    Unorm24,
}

impl Format {
    /// The conversion to the format (FS 17.11: round to nearest), as bits.
    fn q(self, z: f32) -> u32 {
        match self {
            Format::F32 => z.to_bits(),
            Format::Unorm24 => {
                let max = ((1u32 << 24) - 1) as f32;
                (z.clamp(0.0, 1.0) * max + 0.5) as u32
            }
        }
    }

    fn value(self, bits: u32) -> f32 {
        match self {
            Format::F32 => f32::from_bits(bits),
            Format::Unorm24 => bits as f32 / ((1u32 << 24) - 1) as f32,
        }
    }
}

/// One draw of the model: its comparison and its fragments (sample, z).
#[derive(Clone, Debug)]
struct SimDraw {
    func: u32,
    frags: Vec<(usize, f32)>,
}

fn passes(func: u32, z: f32, d: f32) -> bool {
    match func {
        func::LESS => z < d,
        func::LESS_EQUAL => z <= d,
        func::GREATER => z > d,
        func::GREATER_EQUAL => z >= d,
        _ => unreachable!(),
    }
}

/// The output merger on one depth plane: each fragment converted, compared
/// with the stored value as floats (signs of zero compare equal) and stored.
fn run(buf: &mut [u32], format: Format, draws: &[SimDraw]) {
    for d in draws {
        for &(s, z) in &d.frags {
            let q = format.q(z);
            if passes(d.func, format.value(q), format.value(buf[s])) {
                buf[s] = q;
            }
        }
    }
}

/// The same with the comparison made before the conversion (the variant
/// of the proof).
fn run_compare_first(buf: &mut [u32], format: Format, draws: &[SimDraw]) {
    for d in draws {
        for &(s, z) in &d.frags {
            if passes(d.func, z, format.value(buf[s])) {
                buf[s] = format.q(z);
            }
        }
    }
}

const SAMPLES: usize = 64;

/// Fragment depths away from zero (no signed-zero or denormal ties), with
/// many repeats so ties of equal bits happen often.
fn depth(rng: &mut Rng) -> f32 {
    let palette = rng.below(4) == 0;
    if palette {
        [0.25f32, 0.5, 0.125, 0.75][rng.below(4)]
    } else {
        ((rng.next() >> 40) as f32 / (1u64 << 24) as f32).max(1e-6)
    }
}

fn random_draws(rng: &mut Rng, op: Op, n: usize) -> Vec<SimDraw> {
    let funcs = match op {
        Op::Min => [func::LESS, func::LESS_EQUAL],
        Op::Max => [func::GREATER, func::GREATER_EQUAL],
    };
    (0..n)
        .map(|_| SimDraw {
            func: funcs[rng.below(2)],
            frags: (0..rng.below(40)).map(|_| (rng.below(SAMPLES), depth(rng))).collect(),
        })
        .collect()
}

fn start(format: Format, op: Op) -> Vec<u32> {
    let clear = match op {
        Op::Min => 1.0,
        Op::Max => 0.0,
    };
    vec![format.q(clear); SAMPLES]
}

fn order_and_partition_free(op: Op) {
    let mut rng = Rng(0x5eed_0001 + op as u64);
    for format in [Format::F32, Format::Unorm24] {
        for _ in 0..200 {
            let draws = random_draws(&mut rng, op, 12);
            let mut whole = start(format, op);
            run(&mut whole, format, &draws);
            // Any order of the draws, and of fragments within them.
            let mut shuffled = draws.clone();
            rng.shuffle(&mut shuffled);
            for d in &mut shuffled {
                rng.shuffle(&mut d.frags);
            }
            let mut other = start(format, op);
            run(&mut other, format, &shuffled);
            assert_eq!(whole, other, "{format:?} {op:?}: order changed the depth");
            // Any partition: the subset first into its own plane, kept,
            // then the rest drawn onto the kept plane.
            let (mut first, mut rest) = (Vec::new(), Vec::new());
            for d in &draws {
                if rng.below(2) == 0 { first.push(d.clone()) } else { rest.push(d.clone()) }
            }
            let mut kept = start(format, op);
            run(&mut kept, format, &first);
            run(&mut kept, format, &rest);
            assert_eq!(whole, kept, "{format:?} {op:?}: a partition changed the depth");
        }
    }
}

#[test]
fn depth_reuse_min_family_is_order_and_partition_free() {
    order_and_partition_free(Op::Min);
}

#[test]
fn depth_reuse_max_family_is_order_and_partition_free() {
    order_and_partition_free(Op::Max);
}

#[test]
fn depth_reuse_quantize_before_or_after_compare_agree() {
    let mut rng = Rng(0x5eed_0002);
    for op in [Op::Min, Op::Max] {
        for _ in 0..300 {
            let mut draws = random_draws(&mut rng, op, 8);
            // Values that fall between two codes of the format.
            for d in &mut draws {
                for f in &mut d.frags {
                    f.1 = (f.1 + 0.3 / (1u32 << 24) as f32).min(1.0);
                }
            }
            let (mut a, mut b) = (start(Format::Unorm24, op), start(Format::Unorm24, op));
            run(&mut a, Format::Unorm24, &draws);
            rng.shuffle(&mut draws);
            run_compare_first(&mut b, Format::Unorm24, &draws);
            assert_eq!(a, b, "{op:?}");
        }
    }
}

#[test]
fn depth_reuse_signed_zero_tie_is_the_only_float_hazard() {
    // On a float plane +0 and -0 compare equal: with LESS the first zero
    // stays, so the order of a static and a dynamic draw shows in the bits.
    let s = SimDraw { func: func::LESS, frags: vec![(0, 0.0)] };
    let r = SimDraw { func: func::LESS, frags: vec![(0, -0.0)] };
    let (mut a, mut b) = (start(Format::F32, Op::Min), start(Format::F32, Op::Min));
    run(&mut a, Format::F32, &[r.clone(), s.clone()]);
    run(&mut b, Format::F32, &[s.clone(), r.clone()]);
    assert_ne!(a[0], b[0], "the tie is a real hazard on float planes");
    assert_eq!(Format::F32.value(a[0]), Format::F32.value(b[0]), "and the values compare equal");
    // A unorm plane stores both zeros as code 0.
    let (mut a, mut b) = (start(Format::Unorm24, Op::Min), start(Format::Unorm24, Op::Min));
    run(&mut a, Format::Unorm24, &[r.clone(), s.clone()]);
    run(&mut b, Format::Unorm24, &[s, r]);
    assert_eq!(a, b);
}

fn classified(func: u32) -> Fixed {
    Fixed { depth_enable: true, depth_write: true, depth_func: func, ..Fixed::default() }
}

#[test]
fn depth_reuse_classify_qualifying_states() {
    let none = Programs::default();
    assert_eq!(classify(&classified(func::LESS), &none), Class::Write(Op::Min));
    assert_eq!(classify(&classified(func::LESS_EQUAL), &none), Class::Write(Op::Min));
    assert_eq!(classify(&classified(func::GREATER), &none), Class::Write(Op::Max));
    assert_eq!(classify(&classified(func::GREATER_EQUAL), &none), Class::Write(Op::Max));
    for f in [func::EQUAL, func::NOT_EQUAL, func::ALWAYS] {
        assert_eq!(classify(&classified(f), &none), Class::No(Reason::Func));
    }
    assert_eq!(classify(&classified(func::NEVER), &none), Class::Neutral);
    assert_eq!(classify(&Fixed { depth_write: false, ..classified(func::LESS) }, &none), Class::Neutral);
    assert_eq!(classify(&Fixed { depth_enable: false, ..classified(func::LESS) }, &none), Class::Neutral);
    assert_eq!(classify(&classified(func::LESS), &Programs { stores: true }), Class::No(Reason::Stores));
    assert_eq!(classify(&Fixed { colour_writes: true, ..classified(func::LESS) }, &none), Class::No(Reason::Colour));
    assert_eq!(classify(&Fixed { depth_bounds: true, ..classified(func::LESS) }, &none), Class::No(Reason::DepthBounds));
    let stencil = Fixed { stencil_enable: true, stencil_write_mask: 0xff, ..classified(func::LESS) };
    assert_eq!(classify(&stencil, &none), Class::No(Reason::Stencil));
    assert_eq!(classify(&Fixed { stencil_keeps: true, ..stencil }, &none), Class::Write(Op::Min));
    assert_eq!(classify(&Fixed { stencil_write_mask: 0, ..stencil }, &none), Class::Write(Op::Min));
}

fn draw(key: u64, class: Class) -> Draw {
    Draw { key, loose: key, structure: key & 0xffff, prims: Some(100), unknown: false, card: false, class }
}

const MIN: Class = Class::Write(Op::Min);
const CLEAR: Start = Start::Clear { depth_bits: 0x3f80_0000, stencil: None };

#[test]
fn depth_reuse_mixed_families_or_colour_disqualify_pass() {
    let mut p = Pass::new(1, CLEAR);
    p.draw(draw(1, MIN));
    p.draw(draw(2, Class::Neutral));
    assert_eq!(p.qualifies(), Ok(Op::Min));
    p.draw(draw(3, Class::Write(Op::Max)));
    assert_eq!(p.qualifies(), Err(Reason::Mixed));
    let mut p = Pass::new(1, CLEAR);
    p.draw(draw(1, Class::No(Reason::Colour)));
    p.draw(draw(2, MIN));
    assert_eq!(p.qualifies(), Err(Reason::Colour));
    assert_eq!(Pass::new(1, CLEAR).qualifies(), Err(Reason::Empty));
}

/// Frame f-1, frame f (build: keep the statics), frame f+1 (reuse): the
/// kept depth plus the drawn rest equals the whole pass, on random scenes
/// where some draws stay, some change and new ones come.
#[test]
fn depth_reuse_restore_equals_full_redraw() {
    let mut rng = Rng(0x5eed_0003);
    for format in [Format::F32, Format::Unorm24] {
        for _ in 0..100 {
            // A pool of draws by key; a key always draws the same fragments.
            let pool: Vec<SimDraw> = random_draws(&mut rng, Op::Min, 40);
            let pick = |rng: &mut Rng, keep: &[usize]| -> Vec<usize> {
                let mut v: Vec<usize> = keep.to_vec();
                for _ in 0..rng.below(8) {
                    v.push(rng.below(pool.len()));
                }
                rng.shuffle(&mut v);
                v
            };
            let stable: Vec<usize> = (0..20).filter(|_| rng.below(3) != 0).collect();
            let frames: Vec<Vec<usize>> = (0..3).map(|_| pick(&mut rng, &stable)).collect();
            let pass_of = |keys: &[usize]| {
                let mut p = Pass::new(7, CLEAR);
                for &k in keys {
                    p.draw(draw(k as u64 + 1, MIN));
                }
                p
            };
            let sims = |keys: &[usize]| keys.iter().map(|&k| pool[k].clone()).collect::<Vec<_>>();
            // Build in frame 1 against frame 0.
            let (p0, p1, p2) = (pass_of(&frames[0]), pass_of(&frames[1]), pass_of(&frames[2]));
            let s = statics(&p0.keys(), &p1);
            let mut kept_plane = start(format, Op::Min);
            let static_draws: Vec<SimDraw> =
                frames[1].iter().filter(|&&k| s.contains(&(k as u64 + 1))).map(|&k| pool[k].clone()).collect();
            run(&mut kept_plane, format, &static_draws);
            let kept = Kept { start: CLEAR, op: Op::Min, statics: s };
            // Reuse in frame 2.
            let mut whole = start(format, Op::Min);
            run(&mut whole, format, &sims(&frames[2]));
            match decide(Some(&kept), &p2) {
                Decision::Reuse { draw: drawn, skip } => {
                    assert_eq!(drawn.len() + skip.len(), frames[2].len());
                    let rest: Vec<SimDraw> = drawn.iter().map(|&i| pool[frames[2][i]].clone()).collect();
                    let mut restored = kept_plane.clone();
                    run(&mut restored, format, &rest);
                    assert_eq!(restored, whole, "{format:?}");
                }
                Decision::Whole(why) => {
                    assert!(matches!(why, Redraw::NoStatics | Redraw::Missing), "{why:?}");
                }
            }
        }
    }
}

#[test]
fn depth_reuse_missing_static_draw_is_drawn_whole() {
    let kept = Kept { start: CLEAR, op: Op::Min, statics: [1, 2, 3].into_iter().collect() };
    let mut p = Pass::new(1, CLEAR);
    for k in [1, 3, 9] {
        p.draw(draw(k, MIN));
    }
    assert_eq!(decide(Some(&kept), &p), Decision::Whole(Redraw::Missing));
    p.draw(draw(2, MIN));
    p.draw(draw(2, MIN));
    assert_eq!(decide(Some(&kept), &p), Decision::Reuse { draw: vec![2], skip: vec![0, 1, 3, 4] });
    // A key whose reads are unknown proves nothing, so it does not count as
    // seen.
    let mut p = Pass::new(1, CLEAR);
    for k in [1, 2] {
        p.draw(draw(k, MIN));
    }
    p.draw(Draw { unknown: true, ..draw(3, MIN) });
    assert_eq!(decide(Some(&kept), &p), Decision::Whole(Redraw::Missing));
}

#[test]
fn depth_reuse_other_start_or_family_is_drawn_whole() {
    let kept = Kept { start: CLEAR, op: Op::Min, statics: [1].into_iter().collect() };
    let mut p = Pass::new(1, Start::Clear { depth_bits: 0, stencil: None });
    p.draw(draw(1, MIN));
    assert_eq!(decide(Some(&kept), &p), Decision::Whole(Redraw::OtherStart));
    let mut p = Pass::new(1, Start::Prior);
    p.draw(draw(1, MIN));
    assert_eq!(decide(Some(&kept), &p), Decision::Whole(Redraw::OtherStart));
    let mut p = Pass::new(1, CLEAR);
    p.draw(draw(1, Class::Write(Op::Max)));
    assert_eq!(decide(Some(&kept), &p), Decision::Whole(Redraw::OtherOp));
    let mut p = Pass::new(1, CLEAR);
    p.draw(draw(1, MIN));
    p.disqualify(Reason::Query);
    assert_eq!(decide(Some(&kept), &p), Decision::Whole(Redraw::NotQualifying(Reason::Query)));
    assert_eq!(decide(None, &p), Decision::Whole(Redraw::NothingKept));
    // A pass from prior contents keeps nothing.
    let mut p = Pass::new(1, Start::Prior);
    p.draw(draw(1, MIN));
    assert!(statics(&[1].into_iter().collect(), &p).is_empty());
}

#[test]
fn depth_reuse_census_same_changed_and_counterpart() {
    let mut c = Census::default();
    let pass = |depth: usize, keys: &[u64]| {
        let mut p = Pass::new(depth, CLEAR);
        for &k in keys {
            p.draw(draw(k, MIN));
        }
        p
    };
    // Frame 1: two passes on texture 5 (two cascades), one on 6.
    let (_, line) = c.ended(1, pass(5, &[0x1_0001, 0x1_0002, 0x1_0003]));
    assert!(line.is_none());
    c.ended(1, pass(5, &[0x2_0010, 0x2_0011]));
    c.ended(1, pass(6, &[0x3_0020]));
    // Frame 2 records the second cascade first: the counterpart is found by
    // structures, not by order. The first cascade moved (same structures,
    // other keys).
    let (s, line) = c.ended(2, pass(5, &[0x2_0010, 0x2_0011, 0x2_0012]));
    let line = line.expect("frame 1's line");
    assert!(line.starts_with("depth reuse census: frame 1: 3 depth passes, 3 qualify"), "{line}");
    assert_eq!((s.draws, s.same, s.same_loose, s.changed, s.same_prims, s.prims), (3, 2, 2, 0, 200, 300));
    assert!(s.start_same);
    let (s, _) = c.ended(2, pass(5, &[0x9_0001, 0x9_0002, 0x9_0003]));
    assert_eq!((s.same, s.changed), (0, 3));
    // A draw reading card-written memory is same, but not CPU-only same.
    let mut p = pass(6, &[0x3_0020]);
    p.draws[0].card = true;
    let (s, _) = c.ended(2, p);
    assert_eq!((s.same, s.same_cpu_only, s.same_cpu_only_prims), (1, 0, 0));
    let (s, _) = c.ended(2, pass(7, &[0x3_0020]));
    assert!(!s.matched);
    let mut sums = Sums::default();
    let p = pass(5, &[1]);
    sums.add(&p, &compare(None, &p));
    let mut bad = pass(5, &[1]);
    bad.disqualify(Reason::Stencil);
    sums.add(&bad, &compare(None, &bad));
    assert!(sums.line(3).ends_with("not qualifying: [stencil 1]"), "{}", sums.line(3));
}

#[test]
fn depth_reuse_primitives_by_topology() {
    assert_eq!(primitives(4, 300, 2), 200);
    assert_eq!(primitives(5, 10, 1), 8);
    assert_eq!(primitives(2, 10, 0), 5);
    assert_eq!(primitives(1, 7, 3), 21);
}

#[test]
fn depth_reuse_tape_fields_are_json_values() {
    let d = Draw { key: 0xab, loose: 0xab, structure: 1, prims: None, unknown: true, card: true, class: Class::No(Reason::Stencil) };
    let f = tape_fields(&d, 4);
    assert_eq!(f[0], ("dq", "\"no:stencil\"".to_owned()));
    assert_eq!(f[1], ("dp", "4".to_owned()));
    assert_eq!(f[2], ("dk", "\"00000000000000ab\"".to_owned()));
    assert_eq!(f[3], ("dku", "true".to_owned()));
    assert_eq!(f[4], ("dprim", "null".to_owned()));
}

#[test]
fn depth_reuse_track_starts_passes_from_clears() {
    let mut t = Track::default();
    t.cleared(5, CLEAR);
    t.cleared(6, Start::Clear { depth_bits: 0, stencil: Some(0) });
    t.draw(5, draw(1, MIN));
    t.draw(5, draw(2, MIN));
    // Another depth view: the pass on 5 ends, 6 starts from its clear.
    t.draw(6, draw(3, Class::Write(Op::Max)));
    t.disqualify(Reason::Query);
    // Unbound, then 5 again with no clear: from prior contents.
    t.targets(0);
    t.draw(5, draw(4, MIN));
    // A clear of the bound view ends its pass.
    t.cleared(5, CLEAR);
    t.draw(5, draw(5, MIN));
    t.end();
    let got: Vec<(usize, Start, usize, Result<Op, Reason>)> =
        t.ended.iter().map(|p| (p.depth, p.start, p.draws.len(), p.qualifies())).collect();
    assert_eq!(
        got,
        vec![
            (5, CLEAR, 2, Ok(Op::Min)),
            (6, Start::Clear { depth_bits: 0, stencil: Some(0) }, 1, Err(Reason::Query)),
            (5, Start::Prior, 1, Ok(Op::Min)),
            (5, CLEAR, 1, Ok(Op::Min)),
        ]
    );
}
