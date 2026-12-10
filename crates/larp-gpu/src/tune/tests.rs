//! The timing lane's card-free logic (`crate::tune::plan`).

use super::plan::*;

const MANIFEST: &str = r#"{
  "format": "larp-tune-pack v0",
  "translator": "3e127c82",
  "programs": [
    {
      "program": "CS:6d7fe7745ab9c6d8",
      "interface": "00112233aabbccdd",
      "reference": "aaaaaaaaaaaaaaaa",
      "variants": [
        {"id": "aaaaaaaaaaaaaaaa", "knobs": {}, "tier": "Proven", "invariant_slice": "none"},
        {"id": "bbbbbbbbbbbbbbbb", "knobs": {"opt": "0x3", "wave": "split", "host_float": 0}, "tier": "Proven", "invariant_slice": "identical"},
        {"id": "cccccccccccccccc", "knobs": {"opt": "0x1", "note": "a \"q\" \u00e9"}, "tier": "Tested", "invariant_slice": "differs"},
        {"id": "bbbbbbbbbbbbbbbb", "knobs": {}, "tier": "Proven", "invariant_slice": "none"},
        {"id": "dddddddddddddddd", "knobs": null, "tier": "Failed", "invariant_slice": "none"}
      ]
    }
  ]
}"#;

#[test]
fn manifest_reads_programs_and_variants() {
    let m = Manifest::parse(MANIFEST).unwrap();
    assert_eq!(m.translator, "3e127c82");
    assert_eq!(m.programs.len(), 1);
    let p = &m.programs[0];
    assert_eq!(p.program, "cs:6d7fe7745ab9c6d8");
    assert_eq!(p.interface, "00112233aabbccdd");
    assert_eq!(p.variants.len(), 5);
    assert_eq!(p.variants[1].knobs, r#"{"opt":"0x3","wave":"split","host_float":0}"#);
    assert_eq!(p.variants[2].knobs, r#"{"opt":"0x1","note":"a \"q\" é"}"#);
    assert_eq!(p.variants[2].tier, "Tested");
    assert_eq!(p.variants[2].invariant_slice, "differs");
}

#[test]
fn manifest_trim_drops_the_reference_and_repeats_then_caps() {
    let m = Manifest::parse(MANIFEST).unwrap().trimmed(0);
    let ids: Vec<&str> = m.programs[0].variants.iter().map(|v| v.id.as_str()).collect();
    assert_eq!(ids, ["bbbbbbbbbbbbbbbb", "cccccccccccccccc", "dddddddddddddddd"]);
    let m = Manifest::parse(MANIFEST).unwrap().trimmed(2);
    assert_eq!(m.programs[0].variants.len(), 2);
}

#[test]
fn manifest_refuses_another_format() {
    assert!(Manifest::parse(r#"{"format":"larp-tune-pack v1","programs":[]}"#).is_err());
    assert!(Manifest::parse("{").is_err());
    assert!(Manifest::parse(r#"{"format":"larp-tune-pack v0","programs":[{"program":"cs:1"}]}"#).is_err());
}

#[test]
fn runs_interleave_rounds_warm_first() {
    let runs = run_order(2, 2, 1);
    let got: Vec<(Option<u32>, usize)> = runs.iter().map(|r| (r.rep, r.slot)).collect();
    assert_eq!(
        got,
        [(None, 0), (None, 1), (None, 2), (Some(0), 0), (Some(0), 1), (Some(0), 2), (Some(1), 0), (Some(1), 1), (Some(1), 2)]
    );
    assert_eq!(run_order(0, 3, 0).len(), 3);
}

/// Card memory as bytes, a run's dispatch as a write that depends on its
/// pipeline and reads what it writes (accumulates): plays a script and
/// checks every run starts from the title's bytes and the title's own
/// dispatch finds them as they were, with its own pipeline set.
#[test]
fn script_restores_before_every_run_and_before_the_title() {
    let title: Vec<u8> = (0..64u8).collect();
    let runs = run_order(3, 2, 1);
    let mut memory = title.clone();
    let mut saved: Option<Vec<u8>> = None;
    let mut outs: Vec<Option<Vec<u8>>> = vec![None; runs.len()];
    let mut bound = usize::MAX;
    let mut live_set = false;
    for step in script(runs.len()) {
        match step {
            Step::Save => {
                assert!(saved.is_none(), "saved twice");
                saved = Some(memory.clone());
            }
            Step::Restore => memory.clone_from(saved.as_ref().expect("restore before save")),
            Step::Run(i) => {
                assert_eq!(memory, title, "run {i} starts from other bytes than the title's");
                bound = runs[i].slot;
                for (k, b) in memory.iter_mut().enumerate() {
                    *b = b.wrapping_add(1 + (bound as u8) * (k as u8 & 1));
                }
            }
            Step::ReadOut(i) => {
                assert!(outs[i].is_none());
                outs[i] = Some(memory.clone());
            }
            Step::Live => {
                bound = usize::MAX;
                live_set = true;
            }
        }
    }
    assert!(live_set && bound == usize::MAX, "the live pipeline is not set last");
    assert_eq!(memory, title, "the title's dispatch finds other bytes");
    assert!(outs.iter().all(Option::is_some));
    // Same slot, same output, whatever the round.
    for (a, ra) in runs.iter().zip(&outs) {
        for (b, rb) in runs.iter().zip(&outs) {
            assert_eq!(a.slot == b.slot, ra == rb);
        }
    }
    let script = script(4);
    assert_eq!(script.first(), Some(&Step::Save));
    assert_eq!(&script[script.len() - 2..], [Step::Restore, Step::Live]);
}

fn holder(start: u64, len: u64) -> Option<Held> {
    // Two host buffers: title [0x1000, 0x2000) and [0x8000, 0x9000).
    for (buffer, base, size) in [(1usize, 0x1000u64, 0x1000u64), (2, 0x8000, 0x1000)] {
        if start >= base && start < base + size {
            let _ = len;
            return Some(Held { buffer, offset: start - base, left: base + size - start });
        }
    }
    None
}

#[test]
fn buffer_regions_join_clamp_and_leave_textures_out() {
    let writes = [
        (0x1100, 0x1200),
        (0x1180, 0x1300),
        (0x1300, 0x1310),
        (0x1800, 0x1810),
        (0x8f00, u64::MAX),
        (0x5000, 0x6000),
    ];
    let textures = [(0x5000, 0x6000)];
    let regions = buffer_regions(&writes, &textures, holder).unwrap();
    assert_eq!(
        regions,
        [
            Region { buffer: 1, offset: 0x100, len: 0x210 },
            Region { buffer: 1, offset: 0x800, len: 0x10 },
            Region { buffer: 2, offset: 0xf00, len: 0x100 },
        ]
    );
}

#[test]
fn buffer_regions_name_a_span_no_buffer_holds() {
    assert_eq!(buffer_regions(&[(0x1100, 0x1200), (0x4000, 0x4010)], &[], holder), Err(0x4000));
    assert_eq!(buffer_regions(&[], &[], holder), Ok(vec![]));
}

#[test]
fn uav_subresources_of_each_view_kind() {
    let v = |dimension, mip, first_slice, slices, plane| UavRange { dimension, mip, first_slice, slices, plane };
    // 2D, mip 2 of 5.
    assert_eq!(uav_subresources(v(UAV_TEXTURE2D, 2, 0, 1, 0), 5, 1, 1), Some(vec![2]));
    // 2D array: slices 1..3 of 4, mip 1 of 3.
    assert_eq!(uav_subresources(v(UAV_TEXTURE2DARRAY, 1, 1, 2, 0), 3, 4, 1), Some(vec![4, 7]));
    // Array size "all".
    assert_eq!(uav_subresources(v(UAV_TEXTURE2DARRAY, 0, 2, u32::MAX, 0), 1, 4, 1), Some(vec![2, 3]));
    // Plane 1 of a two-plane 2D texture with 2 mips.
    assert_eq!(uav_subresources(v(UAV_TEXTURE2D, 0, 0, 1, 1), 2, 1, 2), Some(vec![2]));
    // Volume: one subresource per mip.
    assert_eq!(uav_subresources(v(UAV_TEXTURE3D, 3, 0, 1, 0), 4, 1, 1), Some(vec![3]));
    // Outside the texture, or a buffer view.
    assert_eq!(uav_subresources(v(UAV_TEXTURE2D, 5, 0, 1, 0), 5, 1, 1), None);
    assert_eq!(uav_subresources(v(UAV_TEXTURE2DARRAY, 0, 3, 2, 0), 1, 4, 1), None);
    assert_eq!(uav_subresources(v(1, 0, 0, 1, 0), 1, 1, 1), None);
}

#[test]
fn layouts_come_from_the_list_then_the_submitted_ones() {
    const ALL: [u32; 6] = [u32::MAX, 0, 0, 0, 0, 0];
    // 3 mips, 2 slices: subresource 4 is mip 1 slice 1.
    let start = [(ALL, 6)];
    assert_eq!(layout_now(4, 3, 2, &start, &[]), Some(6));
    // The list took mips 1..3 of slice 1 to UNORDERED_ACCESS.
    let entries = [([1, 2, 1, 1, 0, 1], 3)];
    assert_eq!(layout_now(4, 3, 2, &start, &entries), Some(3));
    assert_eq!(layout_now(1, 3, 2, &start, &entries), Some(6));
    // A later entry by index wins.
    let entries = [([1, 2, 1, 1, 0, 1], 3), ([4, 0, 0, 0, 0, 0], 7)];
    assert_eq!(layout_now(4, 3, 2, &start, &entries), Some(7));
    // Per-subresource layouts of the lists submitted.
    let start = [([0, 0, 0, 0, 0, 0], 0), ([1, 0, 0, 0, 0, 0], 3)];
    assert_eq!(layout_now(1, 2, 1, &start, &[]), Some(3));
    assert_eq!(layout_now(5, 2, 1, &start, &[]), None);
    assert!(writable_layout(Role::Unordered, 3) && writable_layout(Role::Unordered, 0) && writable_layout(Role::Unordered, 26));
    assert!(!writable_layout(Role::Unordered, 6) && !writable_layout(Role::Unordered, 2));
    assert!(writable_layout(Role::Target, 2) && !writable_layout(Role::Target, 3));
    assert!(writable_layout(Role::Depth, 4) && !writable_layout(Role::Depth, 5));
    assert_eq!(whole_view(false, 6).slices, u32::MAX);
    assert_eq!(whole_view(true, 1).dimension, UAV_TEXTURE3D);
    assert!(copy_held(0, true) && copy_held(0, false) && !copy_held(3, true) && !copy_held(3, false));
}

#[test]
fn frames_take_within_budget_and_carry_the_rest() {
    let mut f = Frames::new(100, 2);
    assert_eq!(f.take(10, "cs:a", 60), Take::Yes(0));
    assert_eq!(f.take(10, "cs:a", 60), Take::Later);
    assert_eq!(f.take(10, "cs:a", 10), Take::Done, "past the most per program");
    assert_eq!(f.take(10, "cs:b", 500), Take::TooBig);
    assert_eq!(f.take(10, "cs:b", 40), Take::Yes(1));
    // Next frame: the command that waited is taken, the done ones are not.
    assert_eq!(f.take(11, "cs:a", 60), Take::Done);
    assert_eq!(f.take(11, "cs:a", 60), Take::Yes(1));
    assert_eq!(f.take(11, "cs:b", 500), Take::Done);
    assert_eq!(f.take(11, "cs:b", 40), Take::Done);
    // Bytes given back are taken again in the same frame.
    let mut f = Frames::new(100, 0);
    assert_eq!(f.take(1, "cs:a", 100), Take::Yes(0));
    assert_eq!(f.take(1, "cs:a", 100), Take::Later);
    f.give_back(100);
    assert_eq!(f.take(1, "cs:a", 100), Take::Yes(2));
}

#[test]
fn outputs_compare_with_the_reference_of_their_round() {
    let runs = run_order(2, 2, 0);
    let h = |s: &str| Some(s.to_owned());
    // Round 0: ref r0, v1 same, v2 differs; round 1: ref changes (atomics?).
    let outs = [h("r0"), h("r0"), h("x"), h("r1"), h("r1"), None];
    let (same, stable) = compare(&runs, &outs);
    assert_eq!(same, [true, true, false, true, true, false]);
    assert!(!stable);
    let outs = [h("r"), h("r"), h("r"), h("r"), h("y"), h("r")];
    let (same, stable) = compare(&runs, &outs);
    assert_eq!(same, [true, true, true, true, false, true]);
    assert!(stable);
}

#[test]
fn row_hash_skips_row_padding() {
    // Two rows of 3 bytes at a pitch of 8, twice deep; padding differs.
    let a = [1, 2, 3, 9, 9, 9, 9, 9, 4, 5, 6, 9, 9, 9, 9, 9, 7, 8, 9, 0, 0, 0, 0, 0, 1, 1, 1];
    let mut b = a;
    b[5] = 77;
    b[20] = 77;
    let hash = |d: &[u8]| {
        let mut h = blake3::Hasher::new();
        hash_rows(&mut h, d, 3, 8, 2, 2);
        hash16(&h)
    };
    assert_eq!(hash(&a), hash(&b));
    let mut c = a;
    c[25] = 2;
    assert_ne!(hash(&a), hash(&c));
    assert_eq!(hash(&a).len(), 16);
}

#[test]
fn lines_are_the_packs_format() {
    let run = Run { rep: Some(3), slot: 1 };
    assert_eq!(
        run_line("cs:6d7f", Some("bbbb"), 900, (7, 12), run, Some(12345), Some("0011223344556677"), true, "[8,4,1]"),
        r#"{"program":"cs:6d7f","variant":"bbbb","frame":900,"cmd":[7,12],"rep":3,"ns":12345,"out":"0011223344556677","same_as_ref":true,"shape":[8,4,1]}"#
    );
    let warm = Run { rep: None, slot: 0 };
    assert_eq!(
        run_line("ps:6d7f", None, 900, (7, 12), warm, None, None, false, r#"{"vtx":3,"inst":1}"#),
        r#"{"program":"ps:6d7f","variant":"ref","frame":900,"cmd":[7,12],"rep":null,"ns":null,"out":null,"same_as_ref":false,"shape":{"vtx":3,"inst":1},"warm":true}"#
    );
    for line in [
        pso_line("cs:6d7f", "bbbb", 12.5, true, r#"{"opt":"0x3"}"#),
        skip_line("cs:6d7f", 900, (7, 12), "a \"why\""),
        done_line(10, &[("x".into(), 2)]),
        cmd_line("cs:6d7f", 900, (7, 12), 4096, 2, true),
    ] {
        assert!(parse_json(&line).is_ok(), "{line}");
    }
    assert_eq!(done_line(10, &[("x".into(), 2)]), r#"{"t":"done","runs":10,"skipped":["x: 2"]}"#);
    assert_eq!(ticks_ns(1000, 3000, 1_000_000_000), Some(2000));
    assert_eq!(ticks_ns(1000, 1500, 10_000_000), Some(50_000));
    assert_eq!(ticks_ns(3000, 1000, 1), None);
    assert_eq!(ticks_ns(0, 1, 0), None);
}

#[test]
fn interface_digest_is_fnv1a_of_the_shader_less_its_dxil() {
    assert_eq!(fnv16(b""), "cbf29ce484222325");
    assert_eq!(fnv16(b"a"), "af63dc4c8601ec8c");
    let a = larp_shader::emit::HostShader {
        stage: larp_shader::HwStage::Cs,
        dxil: vec![1, 2, 3],
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: vec![3],
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0, 0],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
    };
    let b = larp_shader::emit::HostShader { dxil: vec![9; 40], ..a.clone() };
    let bare = larp_shader::emit::HostShader { dxil: Vec::new(), ..a.clone() };
    assert_eq!(super::interface_digest(&a), super::interface_digest(&b));
    assert_eq!(super::interface_digest(&a), fnv16(format!("{bare:?}").as_bytes()));
    let c = larp_shader::emit::HostShader { root_srvs: vec![4], ..a.clone() };
    assert_ne!(super::interface_digest(&a), super::interface_digest(&c));
}
