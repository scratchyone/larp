//! The executor's decisions on synthetic lists, and the determinism
//! checker on small synthetic programs of GFX10 words.

use std::collections::BTreeMap;

use super::engine::*;
use crate::render_graph::Access;

/// CPU stamps by page, set by the test; `None` for unwatched pages.
#[derive(Default)]
struct Pages {
    stamps: BTreeMap<u64, u64>,
    unwatched: Vec<Span>,
    now: u64,
}

impl Pages {
    fn write(&mut self, (s, e): Span) {
        self.now += 1;
        for p in s / 4096..e.div_ceil(4096) {
            self.stamps.insert(p, self.now);
        }
    }
}

impl Cpu for Pages {
    fn stamp(&mut self, (s, e): Span) -> Option<u64> {
        if self.unwatched.iter().any(|u| u.0 < e && s < u.1) {
            return None;
        }
        Some(self.stamps.range(s / 4096..e.div_ceil(4096)).map(|(_, &w)| w).max().unwrap_or(0))
    }

    fn now(&mut self) -> u64 {
        self.now
    }
}

const SRC: Span = (0x1_0000, 0x2_0000);
const MID: Span = (0x2_0000, 0x3_0000);
const OUT: Span = (0x3_0000, 0x4_0000);
const LUT: Span = (0x5_0000, 0x5_1000);

/// A dispatch of program `program` reading `reads` and writing `writes`
/// (each written span read too, as the render graph has unordered views),
/// predicated in slot `slot`.
fn dispatch(program: u64, key: u64, reads: &[Span], writes: &[Span], code: Program, slot: u32) -> Item {
    let mut access = Access::default();
    for &(s, e) in reads.iter().chain(writes) {
        access.read(s, e - s);
    }
    for &(s, e) in writes {
        access.write(s, e - s);
    }
    Item::Exec(Exec { key, program, access, code, kind: Kind::Dispatch, covers: false, slot: Some(slot), zone: 0 })
}

fn covering(item: Item) -> Item {
    match item {
        Item::Exec(e) => Item::Exec(Exec { covers: true, ..e }),
        other => other,
    }
}

fn whys(d: &[Decision]) -> Vec<(bool, Why)> {
    d.iter().map(|d| (d.skip, d.why)).collect()
}

/// Two frames of `list`, the second decided after `between` changes the
/// world; the second frame's decisions.
fn frames(list: &[Item], between: impl FnOnce(&mut Engine, &mut Pages)) -> (Vec<Decision>, Vec<Decision>) {
    let mut engine = Engine::default();
    let mut cpu = Pages::default();
    engine.frame(1);
    let first = engine.decide(list, &mut cpu, true);
    between(&mut engine, &mut cpu);
    engine.frame(2);
    let second = engine.decide(list, &mut cpu, true);
    (first, second)
}

#[test]
fn spans_split_and_keep_their_versions() {
    let mut s = Spans::default();
    s.set((0, 100), 7, 1);
    s.set((40, 60), 9, 2);
    assert_eq!(s.uniform(&[(0, 40)]), Some((7, 1)));
    assert_eq!(s.uniform(&[(60, 100)]), Some((7, 1)));
    assert_eq!(s.uniform(&[(40, 60)]), Some((9, 2)));
    assert_eq!(s.uniform(&[(30, 50)]), None, "two versions");
    assert_eq!(s.uniform(&[(90, 120)]), None, "past the runs: no version");
    let before = s.version((0, 100));
    s.set((40, 60), 9, 2);
    assert_eq!(s.version((0, 100)), before, "the same write gives the same version");
    s.set((50, 51), 10, 3);
    assert_ne!(s.version((0, 100)), before);
    assert_eq!(s.version((0, 40)), {
        let mut t = Spans::default();
        t.set((0, 100), 7, 1);
        t.version((0, 40))
    });
    assert_eq!(s.len(), 5);
}

#[test]
fn a_dispatch_with_unchanged_inputs_is_skipped_the_next_frame() {
    let list = [dispatch(1, 11, &[SRC], &[OUT], Program::WriteOnly, 0)];
    let (first, second) = frames(&list, |_, _| {});
    assert_eq!(whys(&first), [(false, Why::New)]);
    assert_eq!(whys(&second), [(true, Why::Skipped)]);
    assert_eq!(first[0].out, second[0].out, "the same full key writes the same version");
}

#[test]
fn a_cpu_write_to_what_it_reads_runs_it_again() {
    let list = [dispatch(1, 11, &[SRC], &[OUT], Program::WriteOnly, 0)];
    let (_, second) = frames(&list, |_, cpu| cpu.write((0x1_8000, 0x1_8004)));
    assert_eq!(whys(&second), [(false, Why::CpuDirtyRead)]);
}

#[test]
fn a_changed_key_runs_it_again() {
    let mut engine = Engine::default();
    let mut cpu = Pages::default();
    engine.frame(1);
    engine.decide(&[dispatch(1, 11, &[SRC], &[OUT], Program::WriteOnly, 0)], &mut cpu, true);
    engine.frame(2);
    let d = engine.decide(&[dispatch(1, 12, &[SRC], &[OUT], Program::WriteOnly, 0)], &mut cpu, true);
    assert_eq!(whys(&d), [(false, Why::KeyChanged)]);
}

#[test]
fn a_producer_that_runs_again_with_new_inputs_runs_its_consumer() {
    let list = [
        dispatch(1, 11, &[SRC], &[MID], Program::WriteOnly, 0),
        dispatch(2, 22, &[MID, LUT], &[OUT], Program::WriteOnly, 1),
    ];
    let (_, second) = frames(&list, |_, cpu| cpu.write(SRC));
    assert_eq!(whys(&second), [(false, Why::CpuDirtyRead), (false, Why::GpuWrittenRead)]);
}

#[test]
fn a_producer_run_again_with_its_old_full_key_leaves_its_consumer_skipped() {
    // Early cutoff: the producer's output was written over between the
    // frames, so it runs again; it writes the version it wrote before, and
    // its consumer's full key is unchanged.
    let list = [
        covering(dispatch(1, 11, &[SRC], &[MID], Program::WriteOnly, 0)),
        dispatch(2, 22, &[MID, LUT], &[OUT], Program::WriteOnly, 1),
    ];
    let (first, second) = frames(&list, |engine, cpu| engine.untracked(Some(&[MID]), cpu));
    assert_eq!(whys(&second), [(false, Why::OutputsOverwritten), (true, Why::Skipped)]);
    assert_eq!(first[0].out, second[0].out);
}

#[test]
fn an_output_written_over_runs_it_again() {
    let list = [dispatch(1, 11, &[SRC], &[OUT], Program::WriteOnly, 0)];
    let (_, second) = frames(&list, |engine, cpu| engine.untracked(Some(&[(0x3_8000, 0x3_8010)]), cpu));
    assert_eq!(whys(&second), [(false, Why::OutputsOverwritten)]);
}

#[test]
fn a_write_of_unknown_memory_runs_everything_again() {
    let list = [dispatch(1, 11, &[SRC], &[OUT], Program::WriteOnly, 0)];
    let (_, second) = frames(&list, |engine, cpu| engine.untracked(None, cpu));
    assert!(!second[0].skip);
}

#[test]
fn a_dispatch_of_unknown_access_is_never_skipped_and_writes_anything() {
    let unknown = Item::Exec(Exec {
        key: 5,
        program: 5,
        access: Access::unknown(),
        code: Program::WriteOnly,
        kind: Kind::Dispatch,
        covers: false,
        slot: Some(1),
        zone: 0,
    });
    let list = [dispatch(1, 11, &[SRC], &[OUT], Program::WriteOnly, 0), unknown];
    let (_, second) = frames(&list, |_, _| {});
    assert_eq!(whys(&second), [(false, Why::GpuWrittenRead), (false, Why::UnknownAccess)]);
}

#[test]
fn a_nondeterministic_program_is_never_skipped() {
    let list = [dispatch(1, 11, &[SRC], &[OUT], Program::Nondeterministic("image_atomic_add"), 0)];
    let (_, second) = frames(&list, |_, _| {});
    assert_eq!(whys(&second), [(false, Why::Nondeterministic)]);
}

#[test]
fn a_read_of_unwatched_memory_is_never_skipped() {
    let list = [dispatch(1, 11, &[SRC], &[OUT], Program::WriteOnly, 0)];
    let mut engine = Engine::default();
    let mut cpu = Pages { unwatched: vec![SRC], ..Pages::default() };
    for f in 1..3 {
        engine.frame(f);
        let d = engine.decide(&list, &mut cpu, true);
        assert_eq!(whys(&d), [(false, Why::UnwatchedRead)]);
    }
}

#[test]
fn a_program_that_reads_its_outputs_is_not_skipped_on_its_own_output() {
    // Accumulation: each run reads what the last left, so the version
    // changes every frame.
    let list = [dispatch(1, 11, &[SRC], &[OUT], Program::ReadsOutputs, 0)];
    let (_, second) = frames(&list, |_, _| {});
    assert_eq!(whys(&second), [(false, Why::GpuWrittenRead)]);
}

#[test]
fn a_skip_healed_by_the_skip_after_it_is_kept() {
    // A pass that writes all of OUT, then one that reads and writes it:
    // in the second frame OUT holds the second's output, not the first's,
    // and skipping both leaves it as running both would.
    let list = [
        covering(dispatch(1, 11, &[SRC], &[OUT], Program::WriteOnly, 0)),
        dispatch(2, 22, &[LUT], &[OUT], Program::ReadsOutputs, 1),
    ];
    let (first, second) = frames(&list, |_, _| {});
    assert_eq!(whys(&first), [(false, Why::New), (false, Why::New)]);
    assert_eq!(whys(&second), [(true, Why::Skipped), (true, Why::Skipped)]);
}

#[test]
fn a_skip_the_skip_after_it_cannot_heal_is_taken_back() {
    let mut engine = Engine::default();
    let mut cpu = Pages::default();
    let list = |key: u64| {
        [covering(dispatch(1, 11, &[SRC], &[OUT], Program::WriteOnly, 0)), dispatch(2, key, &[LUT], &[OUT], Program::ReadsOutputs, 1)]
    };
    engine.frame(1);
    engine.decide(&list(22), &mut cpu, true);
    engine.frame(2);
    let d = engine.decide(&list(23), &mut cpu, true);
    assert_eq!(whys(&d), [(false, Why::OutputsOverwritten), (false, Why::KeyChanged)]);
}

#[test]
fn a_list_never_ends_with_a_skip_left_unhealed() {
    // The first pass's skip would need the second's, which reads memory a
    // CPU write changed: the first runs.
    let list = [
        covering(dispatch(1, 11, &[SRC], &[OUT], Program::WriteOnly, 0)),
        dispatch(2, 22, &[LUT], &[OUT], Program::ReadsOutputs, 1),
    ];
    let (_, second) = frames(&list, |_, cpu| cpu.write(LUT));
    assert_eq!(whys(&second), [(false, Why::OutputsOverwritten), (false, Why::CpuDirtyRead)]);
}

#[test]
fn verify_mode_decides_but_skips_nothing() {
    let list = [dispatch(1, 11, &[SRC], &[OUT], Program::WriteOnly, 0)];
    let mut engine = Engine::default();
    let mut cpu = Pages::default();
    engine.frame(1);
    engine.decide(&list, &mut cpu, false);
    engine.frame(2);
    let d = engine.decide(&list, &mut cpu, false);
    assert_eq!(whys(&d), [(false, Why::Skipped)]);
}

#[test]
fn a_blacklisted_program_is_never_skipped() {
    let list = [dispatch(1, 11, &[SRC], &[OUT], Program::WriteOnly, 0)];
    let (_, second) = frames(&list, |engine, _| engine.blacklist(1));
    assert_eq!(whys(&second), [(false, Why::Blacklisted)]);
}

#[test]
fn a_write_only_program_on_its_own_output_settles() {
    // A partial writer (its writes may leave bytes as they were): its first
    // output version folds what lay under; run again on its own output it
    // leaves the version, and is skipped from the second frame on.
    let list = [dispatch(1, 11, &[SRC], &[OUT], Program::WriteOnly, 0)];
    let mut engine = Engine::default();
    let mut cpu = Pages::default();
    let mut outs = Vec::new();
    for f in 1..5 {
        engine.frame(f);
        let d = engine.decide(&list, &mut cpu, true);
        outs.push((d[0].skip, d[0].out));
    }
    assert!(!outs[0].0);
    assert!(outs[1..].iter().all(|o| o.0 && o.1 == outs[0].1), "{outs:x?}");
}

#[test]
fn a_partial_writer_over_new_bytes_writes_a_new_version() {
    // What its writes leave as they were changed (a clear of another
    // colour before it): its output version changes, so its readers run.
    let clear = |colour: u64| {
        Item::Exec(Exec {
            key: colour,
            program: 9,
            access: {
                let mut a = Access::default();
                a.write(OUT.0, OUT.1 - OUT.0);
                a
            },
            code: Program::WriteOnly,
            kind: Kind::Clear,
            covers: true,
            slot: None,
            zone: 0,
        })
    };
    let partial = dispatch(1, 11, &[SRC], &[OUT], Program::WriteOnly, 0);
    let reader = dispatch(2, 22, &[OUT], &[MID], Program::WriteOnly, 1);
    let mut engine = Engine::default();
    let mut cpu = Pages::default();
    engine.frame(1);
    let a = engine.decide(&[clear(1), partial.clone(), reader.clone()], &mut cpu, true);
    engine.frame(2);
    let b = engine.decide(&[clear(2), partial.clone(), reader.clone()], &mut cpu, true);
    assert_ne!(a[1].out, b[1].out);
    assert_eq!(whys(&b)[2], (false, Why::GpuWrittenRead));
    engine.frame(3);
    let c = engine.decide(&[clear(2), partial, reader], &mut cpu, true);
    assert_eq!(b[1].out, c[1].out, "the same clear, then the same pass: the same bytes");
    assert_eq!(whys(&c)[1..], [(false, Why::OutputsOverwritten), (true, Why::Skipped)]);
}

#[test]
fn lists_decided_in_submission_order_see_each_others_writes() {
    // The consumer's list is decided after the producer's: a change the
    // producer's list makes in a frame reaches the consumer that frame.
    let producer = [dispatch(1, 11, &[SRC], &[MID], Program::WriteOnly, 0)];
    let consumer = [dispatch(2, 22, &[MID], &[OUT], Program::WriteOnly, 0)];
    let mut engine = Engine::default();
    let mut cpu = Pages::default();
    for f in 1..3 {
        engine.frame(f);
        engine.decide(&producer, &mut cpu, true);
        engine.decide(&consumer, &mut cpu, true);
    }
    cpu.write(SRC);
    engine.frame(3);
    assert!(!engine.decide(&producer, &mut cpu, true)[0].skip);
    let d = engine.decide(&consumer, &mut cpu, true);
    assert_eq!(whys(&d), [(false, Why::GpuWrittenRead)]);
}

mod determinism {
    use super::super::determinism::of;
    use super::super::engine::Program;
    use larp_shader::ir::Program as Ir;
    use larp_shader::native::ComputeIo;

    /// Four user SGPRs (s0-s3), group ids x and y in s4 and s5, thread ids
    /// x and y in v0 and v1; groups of 8 by 8 (as `fusion_tests`).
    fn io() -> ComputeIo {
        ComputeIo { rsrc2: 4 << 1 | 1 << 7 | 1 << 8 | 1 << 11, threads: [8, 8, 1] }
    }

    const S_ENDPGM: u32 = 0xBF81_0000;

    fn s_lshl(d: u32, s: u32, by: u32) -> u32 {
        0x8000_0000 | 0x1e << 23 | d << 16 | (128 + by) << 8 | s
    }

    fn v_add(d: u32, src0: u32, v: u32) -> u32 {
        0x25 << 25 | d << 17 | v << 9 | src0
    }

    /// Its pixel into v2 (x) and v3 (y).
    fn pixel() -> Vec<u32> {
        vec![s_lshl(6, 4, 3), v_add(2, 6, 0), s_lshl(7, 5, 3), v_add(3, 7, 1)]
    }

    /// A 2D image instruction `op` of v[4:7] at v[2:3], descriptor s[rsrc:rsrc+7].
    fn image(op: u32, rsrc: u32) -> [u32; 2] {
        [0b111100 << 26 | op << 18 | 1 << 12 | 0xf << 8 | 1 << 3, 2 | 4 << 8 | (rsrc >> 2) << 16]
    }
    const IMAGE_LOAD: u32 = 0x00;
    const IMAGE_STORE: u32 = 0x08;
    const IMAGE_ATOMIC_ADD: u32 = 0x11;

    /// `buffer_store_dword v4, v2, s[16:19], 0 offen`.
    const BUFFER_STORE: [u32; 2] = [0b111000 << 26 | 0x1c << 18 | 1 << 12, 2 | 4 << 8 | 4 << 16 | 0x80 << 24];
    /// `ds_add_u32 v2, v3`.
    const DS_ADD: [u32; 2] = [0b110110 << 26, 2 | 3 << 8];
    /// `ds_write_b32 v2, v3`.
    const DS_WRITE: [u32; 2] = [0b110110 << 26 | 0x0d << 18, 2 | 3 << 8];
    /// `s_memtime s[10:11]`.
    const S_MEMTIME: [u32; 2] = [0b111101 << 26 | 0x24 << 18 | 10 << 6, 0];

    fn program(words: &[u32]) -> Ir {
        let mut words = words.to_vec();
        words.push(S_ENDPGM);
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        larp_shader::ir::build(&code, true, 16).expect("ir::build")
    }

    fn names(words: &[u32]) -> Vec<String> {
        let code: Vec<u8> = words.iter().chain([&S_ENDPGM]).flat_map(|w| w.to_le_bytes()).collect();
        larp_shader::gfx10::decode(&code).expect("decode").iter().map(|i| i.text(true)).collect()
    }

    fn with(tail: &[u32]) -> Vec<u32> {
        let mut w = pixel();
        w.extend(tail);
        w
    }

    #[test]
    fn the_words_say_what_they_should() {
        let first = |w: &[u32]| names(w)[0].split(' ').next().unwrap_or("").to_owned();
        assert_eq!(first(&BUFFER_STORE), "buffer_store_dword");
        assert_eq!(first(&DS_ADD), "ds_add_u32");
        assert_eq!(first(&DS_WRITE), "ds_write_b32");
        assert_eq!(first(&S_MEMTIME), "s_memtime");
        assert_eq!(first(&image(IMAGE_ATOMIC_ADD, 8)), "image_atomic_add");
    }

    #[test]
    fn a_store_at_its_own_pixel_is_write_only() {
        let words = with(&[image(IMAGE_LOAD, 8), image(IMAGE_STORE, 16)].concat());
        assert_eq!(of(&program(&words), Some(&io())), Program::WriteOnly);
    }

    #[test]
    fn a_load_through_the_stored_descriptor_reads_outputs() {
        let words = with(&[image(IMAGE_LOAD, 16), image(IMAGE_STORE, 16)].concat());
        assert_eq!(of(&program(&words), Some(&io())), Program::ReadsOutputs);
    }

    #[test]
    fn a_store_away_from_its_pixel_is_nondeterministic() {
        // The address is the thread id alone: every group writes one tile.
        let words = [v_add(2, 128, 0), v_add(3, 128, 1), image(IMAGE_STORE, 16)[0], image(IMAGE_STORE, 16)[1]];
        assert!(matches!(of(&program(&words), Some(&io())), Program::Nondeterministic(_)));
    }

    #[test]
    fn atomics_buffer_stores_and_clocks_are_nondeterministic() {
        for tail in [image(IMAGE_ATOMIC_ADD, 16).to_vec(), BUFFER_STORE.to_vec(), DS_ADD.to_vec(), S_MEMTIME.to_vec()] {
            let words = with(&tail);
            assert!(
                matches!(of(&program(&words), Some(&io())), Program::Nondeterministic(_)),
                "{:?}",
                names(&words)
            );
        }
    }

    #[test]
    fn plain_lds_writes_are_allowed() {
        let words = with(&[DS_WRITE.as_slice(), &image(IMAGE_STORE, 16)].concat());
        assert_eq!(of(&program(&words), Some(&io())), Program::WriteOnly);
    }

    #[test]
    fn a_stage_that_is_not_compute_never_stores_provably() {
        let words = with(&image(IMAGE_STORE, 16));
        assert!(matches!(of(&program(&words), None), Program::Nondeterministic(_)));
    }
}
