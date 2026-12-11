//! Round trips of the recorded forms (no card needed).

use super::custom;
use super::rec::{Rd, Rec};

fn map(run: u64, ours: u64) {
    super::play_objects().set(run, ours as crate::object::This);
}

fn word(p: *const u8, at: usize) -> u64 {
    // SAFETY: inside a test buffer.
    unsafe { p.add(at).cast::<u64>().read_unaligned() }
}

#[test]
fn barriers_map_their_resources() {
    map(0x1000, 0xa000);
    map(0x2000, 0xb000);
    map(0x3000, 0xc000);
    let mut b = [0u8; 64];
    b[0..4].copy_from_slice(&1u32.to_le_bytes());
    b[8..16].copy_from_slice(&0x1000u64.to_le_bytes());
    b[16..24].copy_from_slice(&0x2000u64.to_le_bytes());
    b[32..36].copy_from_slice(&0u32.to_le_bytes());
    b[40..48].copy_from_slice(&0x3000u64.to_le_bytes());
    b[48..56].copy_from_slice(&0x77u64.to_le_bytes());
    let mut r = Rec::new(1, 26);
    custom::enc_barriers(&mut r, 2, b.as_ptr());
    let mut rd = Rd::new(r.payload());
    let p = custom::dec_barriers(&mut rd);
    assert_eq!(word(p, 8), 0xa000);
    assert_eq!(word(p, 16), 0xb000);
    assert_eq!(word(p, 40), 0xc000);
    assert_eq!(word(p, 48), 0x77, "a transition's subresource word stays");
}

#[test]
fn barrier_groups_map_texture_and_buffer_records() {
    map(0x4000, 0xd000);
    map(0x5000, 0xe000);
    let tex = {
        let mut t = [0u8; 64];
        t[24..32].copy_from_slice(&0x4000u64.to_le_bytes());
        t
    };
    let buf = {
        let mut t = [0u8; 40];
        t[16..24].copy_from_slice(&0x5000u64.to_le_bytes());
        t
    };
    let global = [7u8; 16];
    let mut groups = [0u8; 48];
    for (i, (kind, ptr)) in [
        (1u32, tex.as_ptr()),
        (2, buf.as_ptr()),
        (0, global.as_ptr()),
    ]
    .into_iter()
    .enumerate()
    {
        groups[i * 16..i * 16 + 4].copy_from_slice(&kind.to_le_bytes());
        groups[i * 16 + 4..i * 16 + 8].copy_from_slice(&1u32.to_le_bytes());
        groups[i * 16 + 8..i * 16 + 16].copy_from_slice(&(ptr as u64).to_le_bytes());
    }
    let mut r = Rec::new(2, 146);
    custom::enc_groups(&mut r, 3, groups.as_ptr());
    let mut rd = Rd::new(r.payload());
    let p = custom::dec_groups(&mut rd);
    let t = word(p, 8) as *const u8;
    let b = word(p, 24) as *const u8;
    let g = word(p, 40) as *const u8;
    assert_eq!(word(t, 24), 0xd000);
    assert_eq!(word(b, 16), 0xe000);
    // SAFETY: the decoded global record's copy.
    assert_eq!(unsafe { std::slice::from_raw_parts(g, 16) }, &global);
}

#[test]
fn stream_carries_code_layout_and_root() {
    map(0x6000, 0xf000);
    let vs: Vec<u8> = (0..100u8).collect();
    let name = b"POSITION\0";
    let mut elem = [0u8; 32];
    elem[0..8].copy_from_slice(&(name.as_ptr() as u64).to_le_bytes());
    elem[8..12].copy_from_slice(&3u32.to_le_bytes());
    let mut s = vec![0u8; 16 + 24 + 24];
    s[0..4].copy_from_slice(&0u32.to_le_bytes());
    s[8..16].copy_from_slice(&0x6000u64.to_le_bytes());
    s[16..20].copy_from_slice(&1u32.to_le_bytes());
    s[24..32].copy_from_slice(&(vs.as_ptr() as u64).to_le_bytes());
    s[32..40].copy_from_slice(&(vs.len() as u64).to_le_bytes());
    s[40..44].copy_from_slice(&12u32.to_le_bytes());
    s[48..56].copy_from_slice(&(elem.as_ptr() as u64).to_le_bytes());
    s[56..60].copy_from_slice(&1u32.to_le_bytes());
    let mut desc = [0u8; 16];
    desc[0..8].copy_from_slice(&(s.len() as u64).to_le_bytes());
    desc[8..16].copy_from_slice(&(s.as_ptr() as u64).to_le_bytes());
    let mut r = Rec::new(0, 86);
    custom::enc_stream(&mut r, 0, desc.as_ptr());
    let mut rd = Rd::new(r.payload());
    let d = custom::dec_stream(&mut rd);
    assert_eq!(word(d, 0), s.len() as u64);
    let st = word(d, 8) as *const u8;
    assert_eq!(word(st, 8), 0xf000, "root signature mapped");
    let code = word(st, 24) as *const u8;
    assert_eq!(word(st, 32), 100);
    // SAFETY: the decoded bytecode's copy.
    assert_eq!(unsafe { std::slice::from_raw_parts(code, 100) }, &vs[..]);
    assert_ne!(code, vs.as_ptr());
    let el = word(st, 48) as *const u8;
    let n = word(el, 0) as *const u8;
    // SAFETY: the decoded name's copy.
    assert_eq!(unsafe { std::slice::from_raw_parts(n, 9) }, name);
    assert_eq!(rd.left().len(), 0, "everything read back");
}

#[test]
fn records_parse_back() {
    let mut s = super::rec::MAGIC.to_vec();
    for (k, payload) in [(1u64, &b"ab"[..]), (2, &b""[..])] {
        let len = (super::rec::HEADER + payload.len()) as u32;
        s.extend_from_slice(&len.to_le_bytes());
        s.extend_from_slice(&k.to_le_bytes());
        s.extend_from_slice(&9u32.to_le_bytes());
        s.push(4);
        s.extend_from_slice(&30u16.to_le_bytes());
        s.extend_from_slice(payload);
    }
    let r = super::rec::records(&s).unwrap();
    assert_eq!(r.len(), 2);
    assert_eq!(
        (r[0].seq, r[0].thread, r[0].table, r[0].slot, r[0].payload),
        (1, 9, 4, 30, &b"ab"[..])
    );
    assert_eq!(r[1].payload.len(), 0);
}

#[test]
fn the_live_oracle_takes_a_range_or_the_window() {
    use super::bench::LiveFrames;
    assert_eq!(
        super::oracle_frames("window"),
        Some(LiveFrames::Window { most: None })
    );
    assert_eq!(
        super::oracle_frames("window:4"),
        Some(LiveFrames::Window { most: Some(4) })
    );
    assert_eq!(super::oracle_frames("window:0"), None);
    assert_eq!(super::oracle_frames("window:x"), None);
    assert_eq!(
        super::oracle_frames("120:128"),
        Some(LiveFrames::Range(120, 128))
    );
    assert_eq!(
        super::oracle_frames(" 3 : 5 "),
        Some(LiveFrames::Range(3, 5))
    );
    assert_eq!(super::oracle_frames("arm"), None);
    assert_eq!(super::oracle_frames("1:x"), None);
}

#[test]
fn the_window_follows_a_route_start_after_a_delay() {
    use std::time::Duration;
    assert_eq!(super::route_delay("route"), Some(Duration::from_secs(10)));
    assert_eq!(
        super::route_delay("route:2.5"),
        Some(Duration::from_millis(2500))
    );
    assert_eq!(super::route_delay("route:0"), Some(Duration::ZERO));
    assert_eq!(super::route_delay("routes"), None);
    assert_eq!(super::route_delay("route:-1"), None);
    assert_eq!(super::route_delay("120"), None);
}

#[test]
fn a_journal_of_title_reads_round_trips() {
    use super::side::Journal;
    let j = Journal(vec![
        (0x2000_0000, vec![1, 2, 3]),
        (0x2000_1000, vec![9; 80]),
    ]);
    let mut r = Rec::event(super::rec::Ev::Side);
    j.put(&mut r);
    r.v(0xabcdu16);
    let mut rd = Rd::new(r.payload());
    let back = Journal::read(&mut rd);
    assert_eq!(back.0, j.0);
    assert_eq!(
        rd.v::<u16>(),
        0xabcd,
        "the reader stops at the journal's end"
    );
}

#[test]
fn the_runs_arena_answers_and_read_back_cases_play_back() {
    crate::bvh::replay_answer(0, 0x5000, 0x300);
    crate::bvh::replay_answer(0, 0x5000, 0x400);
    assert_eq!(
        crate::bvh::replayed_answer(0, 0x5000),
        0x400,
        "the latest answer stands"
    );
    assert_eq!(crate::bvh::replayed_answer(1, 0x5000), 0);
    use crate::copyback::buffers::Case;
    for c in [
        Case::RegionMap,
        Case::QueryTarget,
        Case::WaterTarget,
        Case::Item,
        Case::ReadMap,
    ] {
        assert_eq!(Case::from_u8(c as u8), Some(c));
    }
    assert_eq!(Case::from_u8(5), None);
}
