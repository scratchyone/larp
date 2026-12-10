//! Compute threadgroup coarsening (`super::cs_coarsen`): which programs take it, what they
//! declare, and that a coarsened program does what the console's groups did, thread for
//! thread, on the CPU interpreter (`bitcode::interp::run_thread`).

use super::super::bitcode::{Module, interp};
use super::super::shader::{GROUP_COARSE_AS_MADE, GROUP_COARSE_COUNT_BITS, LAST_MODULE, USER_GROUP_BASE, USER_GROUP_COARSE};
use super::super::UserData;
use super::Parts;
use super::{TEST_HOST_NVIDIA, TEST_HOST_WAVE32, set_test_cs_coarsen};
use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_BARRIER: u32 = 0xBF8A_0000;

const fn s_mov_b32(dst: u8, src: u8) -> u32 {
    0xBE80_0300 | (dst as u32) << 16 | src as u32
}

const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
    [0xF408_0000 | (dst as u32) << 6 | (base as u32) >> 1, 0xFA00_0000]
}

/// `v_mov_b32 vdst, src` (`src` a 9-bit operand: SGPR n is n, VGPR n is 256 + n).
const fn v_mov_b32(dst: u8, src: u16) -> u32 {
    0x7E00_0200 | (dst as u32) << 17 | src as u32
}

/// `v_add_nc_u32 vdst, src0, vsrc1`.
const fn v_add_nc_u32(dst: u8, src0: u16, vsrc1: u8) -> u32 {
    0x25 << 25 | (dst as u32) << 17 | (vsrc1 as u32) << 9 | src0 as u32
}

const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

/// A compute program of `threads` that stores its group's x and y, its thread's x and y and
/// a sum of them: s0 the output view's table, group ids in s1 and s2, thread ids in v0 and v1.
fn program(threads: [u32; 3], lds_blocks: u32, barrier: bool) -> NativeProgram {
    let mut words = vec![s_mov_b32(4, 0), s_mov_b32(5, 0x80)];
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    words.push(v_mov_b32(2, 1));
    words.push(v_mov_b32(3, 2));
    words.push(v_add_nc_u32(4, 256 + 2, 0));
    words.push(v_add_nc_u32(5, 256 + 3, 1));
    if barrier {
        words.push(S_BARRIER);
    }
    for (k, v) in [2u8, 3, 0, 1, 4, 5].into_iter().enumerate() {
        words.extend_from_slice(&buffer_store_dword(v, 8, 4 * k as u16));
    }
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo {
            // one user SGPR, group ids in x and y, thread ids in x and y, LDS in 512-byte blocks
            rsrc2: 1 << 1 | 1 << 7 | 1 << 8 | 1 << 11 | lds_blocks << 15,
            threads,
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

struct Made {
    dxil: Vec<u8>,
    module: Module,
    user: Vec<UserData>,
}

/// `native` lowered with `k` console groups a host group, on an NVIDIA host or not.
fn lowered(native: &NativeProgram, k: u32, nvidia: bool) -> Made {
    let was = (set_test_cs_coarsen(Some(k)), TEST_HOST_NVIDIA.replace(Some(nvidia)), TEST_HOST_WAVE32.replace(Some(nvidia)));
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let stage_io = io::raise(&p, native).expect("io::raise");
    let l = super::lower(&Parts {
        native,
        p: &p,
        st: &st,
        io: &stage_io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .expect("lower");
    set_test_cs_coarsen(was.0);
    TEST_HOST_NVIDIA.set(was.1);
    TEST_HOST_WAVE32.set(was.2);
    let module = LAST_MODULE.with(|m| m.borrow_mut().take()).expect("a finished module");
    Made { dxil: l.dxil, module, user: l.user_data }
}

fn word_index(user: &[UserData], kind: u32) -> Option<&UserData> {
    user.iter().find(|u| u.root == RootType::Other(kind))
}

/// The coarsening a translation took: the console groups a host group runs (its
/// `USER_GROUP_COARSE` word's slot), 1 when none.
pub(crate) fn coarse_of(user: &[UserData]) -> u32 {
    word_index(user, USER_GROUP_COARSE).map_or(1, |u| u32::from(u.slot))
}

/// The `[numthreads]` a DXIL container's PSV0 declares.
fn psv_threads(dxil: &[u8]) -> [u32; 3] {
    let at = dxil.windows(4).position(|w| w == b"PSV0").expect("PSV0") + 8;
    // PSVRuntimeInfo0 (24 bytes) and info1 (stage, uses view id, ...), then the thread counts
    // of PSVRuntimeInfo2 at bytes 36..48 of the info.
    let info = &dxil[at + 4..];
    let word = |k: usize| u32::from_le_bytes(info[k..k + 4].try_into().unwrap());
    [word(36), word(40), word(44)]
}

/// What one thread of `m` does as thread `flat` of group `group`, with the user-data words
/// `user` (whether it ended within the limit, and its effects); `None` for a run that does
/// nothing (no effect, no store).
fn run(m: &Module, seed: u64, group: [u32; 3], flat: u32, threads: [u32; 3], user: Vec<(u32, u32)>) -> Option<(bool, Vec<(u64, Vec<u64>)>)> {
    let r = interp::run_thread(m, seed, 20_000, interp::Thread { group, flat, threads, user, ..Default::default() });
    let idle = r.finished && r.effects.len() == 1 && r.effects[0] == (u64::MAX, Vec::new());
    (!idle).then_some((r.finished, r.effects))
}

/// Every check of [`equivalent`] that failed, as text; empty when the coarsened program does
/// what the console groups do. `base` is the program as translated without coarsening,
/// `coarse` with `k` console groups a host group of `32 * k` threads; `threads` is the
/// console group. Dispatches of `gx` x `gy` console groups: as the host dispatches them in
/// one part, in a second part, and as made (the title's own count).
pub(crate) fn mismatches(base: (&Module, &[UserData]), coarse: (&Module, &[UserData]), threads: [u32; 3], k: u32, gx: u32, gy: u32, seeds: &[u64], flats: &[u32]) -> Vec<String> {
    let mut bad = Vec::new();
    let base_user: Vec<(u32, u32)> = word_index(base.1, USER_GROUP_BASE).map(|u| (u.index, 0)).into_iter().collect();
    let Some(word) = word_index(coarse.1, USER_GROUP_COARSE) else {
        return vec!["no USER_GROUP_COARSE word".into()];
    };
    let host = [32 * k, 1, 1];
    let span = 65_535 * k;
    // (word, host groups in x, the console group of host group h's run `sub`)
    let modes: [(u32, u32, Box<dyn Fn(u32, u32) -> Option<u32>>); 3] = [
        (gx, gx.div_ceil(k), Box::new(move |h, sub| (h * k + sub < gx).then_some(h * k + sub))),
        (1 << GROUP_COARSE_COUNT_BITS | gx, gx.div_ceil(k), Box::new(move |h, sub| (h * k + sub < gx).then_some(span + h * k + sub))),
        (GROUP_COARSE_AS_MADE, gx, Box::new(move |h, sub| (sub == 0).then_some(h))),
    ];
    for &seed in seeds {
        for (w, hx, console) in &modes {
            for h in 0..*hx {
                for y in 0..gy {
                    for sub in 0..k {
                        for &f in flats {
                            let got = run(coarse.0, seed, [h, y, 0], sub * 32 + f, host, vec![(word.index, *w)]);
                            let want = console(h, sub).and_then(|g| run(base.0, seed, [g, y, 0], f, threads, base_user.clone()));
                            if got != want {
                                bad.push(format!("word {w:#x} seed {seed}: host group ({h}, {y}) thread {}", sub * 32 + f));
                            }
                        }
                    }
                }
            }
        }
    }
    bad
}

#[test]
fn eligible_programs_run_two_or_four_console_groups_a_host_group() {
    for threads in [[8, 4, 1], [32, 1, 1], [4, 4, 2]] {
        let native = program(threads, 0, false);
        let base = lowered(&native, 1, true);
        assert_eq!(coarse_of(&base.user), 1);
        assert_eq!(psv_threads(&base.dxil), threads);
        for k in [2, 4] {
            let coarse = lowered(&native, k, true);
            assert_eq!(coarse_of(&coarse.user), k, "{threads:?}");
            assert_eq!(psv_threads(&coarse.dxil), [32 * k, 1, 1], "{threads:?}");
            assert!(word_index(&coarse.user, USER_GROUP_BASE).is_none());
            let bad = mismatches((&base.module, &base.user), (&coarse.module, &coarse.user), threads, k, 5, 2, &[1, 2], &[0, 1, 7, 8, 30, 31]);
            assert!(bad.is_empty(), "{threads:?} k {k}: {bad:#?}");
            // the check sees a wrong numbering: this program read as running `6 - k` groups
            let wrong = mismatches((&base.module, &base.user), (&coarse.module, &coarse.user), threads, 6 - k, 5, 2, &[1], &[0, 31]);
            assert!(!wrong.is_empty(), "{threads:?} k {k}: a wrong numbering passed");
        }
    }
}

#[test]
fn programs_the_merge_could_change_are_translated_as_before() {
    let cases = [
        ("group-shared memory", program([8, 4, 1], 1, false), true),
        ("a barrier", program([8, 4, 1], 0, true), true),
        ("a group of 64 threads", program([8, 8, 1], 0, false), true),
        ("a group of 16 threads", program([4, 4, 1], 0, false), true),
        ("a host that is not NVIDIA's", program([8, 4, 1], 0, false), false),
    ];
    for (what, native, nvidia) in cases {
        let off = lowered(&native, 1, nvidia);
        let on = lowered(&native, 2, nvidia);
        assert_eq!(coarse_of(&on.user), 1, "{what}");
        assert!(off.dxil == on.dxil, "{what}: the translation changed");
    }
}

#[test]
fn the_coarse_word_matches_the_clamps_packing() {
    // The host's clamp (`larp-gpu` `indirect.rs`) packs the part at bit 18; four console
    // groups a host group still number 65,535 x 4 groups a part below it.
    assert_eq!(GROUP_COARSE_COUNT_BITS, 18);
    assert!(65_535 * 4 < 1 << GROUP_COARSE_COUNT_BITS);
}

/// Every compute program of a `created-shaders.bin` corpus (`LARP_COARSEN_CORPUS`), on an
/// NVIDIA host with waves of 32: a program coarsening leaves out translates byte for byte as
/// with it off, and a coarsened one does what its console groups do on the interpreter. With
/// `LARP_COARSEN_OUT`, writes each coarsened translation there (for `dxv`) and a TSV of every
/// program's hash, group, coarsening and translation digests.
#[test]
#[ignore = "needs a shader corpus (LARP_COARSEN_CORPUS)"]
fn corpus_coarsening_is_exact() {
    use std::io::Write;
    let Ok(path) = std::env::var("LARP_COARSEN_CORPUS") else { return };
    let out = std::env::var("LARP_COARSEN_OUT").ok().map(std::path::PathBuf::from);
    if let Some(o) = &out {
        std::fs::create_dir_all(o).unwrap();
    }
    let mut tsv = out.as_ref().map(|o| std::fs::File::create(o.join("coarsen.tsv")).unwrap());
    let k: u32 = std::env::var("LARP_COARSEN_K").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    crate::emit::set_host_max_wave(32);
    crate::emit::set_host_nvidia(true);
    let bytes = std::fs::read(path).unwrap();
    assert!(bytes.starts_with(b"VICPSHD1"));
    let (mut o, mut seen) = (8, std::collections::HashSet::<String>::new());
    let (mut programs, mut coarsened, mut same, mut failed) = (0, 0, 0, Vec::new());
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        if o + n > bytes.len() {
            break;
        }
        let raw = &bytes[o..o + n];
        o += n;
        let Ok(c) = crate::Container::parse(raw) else { continue };
        let Some(d) = c.part(crate::FourCC::DXIL) else { continue };
        let Ok(progs) = crate::native_programs(d.data) else { continue };
        let Some(nat) = progs.into_iter().find(|p| p.stage == HwStage::Cs) else { continue };
        let StageIo::Cs(cs) = nat.io else { continue };
        let hash = format!("{:016x}", super::super::by_hash::hash(&c));
        if !seen.insert(hash.clone()) {
            continue;
        }
        programs += 1;
        let translate = |k| {
            set_test_cs_coarsen(Some(k));
            let shader = crate::emit::translate(raw);
            set_test_cs_coarsen(None);
            let module = LAST_MODULE.with(|m| m.borrow_mut().take());
            shader.map(|s| (s, module))
        };
        let (Ok((off, off_m)), Ok((on, on_m))) = (translate(1), translate(k)) else {
            if let Some(t) = &mut tsv {
                writeln!(t, "{hash}\t{:?}\t-\tuntranslated", cs.threads).unwrap();
            }
            continue;
        };
        let taken = coarse_of(&on.user_data);
        let digest = |b: &[u8]| blake3::hash(b).to_hex()[..16].to_string();
        let verdict = if taken == 1 {
            if off.dxil == on.dxil && off.user_data == on.user_data {
                same += 1;
                "same".to_string()
            } else {
                failed.push(format!("{hash}: not coarsened, yet its translation changed"));
                "CHANGED".to_string()
            }
        } else {
            coarsened += 1;
            let (Some(off_m), Some(on_m)) = (off_m, on_m) else { panic!("modules") };
            let bad = mismatches((&off_m, &off.user_data), (&on_m, &on.user_data), cs.threads, taken, 3, 2, &[7], &[0, 5, 31]);
            if let Some(o) = &out {
                std::fs::write(o.join(format!("{hash}.k{taken}.dxil")), &on.dxil).unwrap();
            }
            if bad.is_empty() {
                "exact".to_string()
            } else {
                failed.push(format!("{hash}: {} mismatches, first {}", bad.len(), bad[0]));
                "MISMATCH".to_string()
            }
        };
        if let Some(t) = &mut tsv {
            writeln!(t, "{hash}\t{:?}\t{taken}\t{verdict}\t{}\t{}", cs.threads, digest(&off.dxil), digest(&on.dxil)).unwrap();
        }
    }
    eprintln!("corpus: {programs} compute programs, {coarsened} coarsened (k {k}) and exact on the interpreter, {same} left as they were");
    assert!(failed.is_empty(), "{failed:#?}");
}
