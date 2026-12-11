//! Pointwise programs and the ones that are not, as small programs of
//! GFX10 words (each checked against its SP3 text).

use super::*;

/// Four user SGPRs (s0-s3), group ids x and y in s4 and s5, thread ids x
/// and y in v0 and v1; groups of `threads`.
fn io(threads: [u32; 3]) -> ComputeIo {
    ComputeIo { rsrc2: 4 << 1 | 1 << 7 | 1 << 8 | 1 << 11, threads }
}

const S_ENDPGM: u32 = 0xBF81_0000;
const S_BARRIER: u32 = 0xBF8A_0000;

/// `s_lshl_b32 s<d>, s<s>, <by>`.
fn s_lshl(d: u32, s: u32, by: u32) -> u32 {
    0x8000_0000 | 0x1e << 23 | d << 16 | (128 + by) << 8 | s
}

/// `v_add_nc_u32 v<d>, <src0>, v<v>` (`src0`: an operand code).
fn v_add(d: u32, src0: u32, v: u32) -> u32 {
    0x25 << 25 | d << 17 | v << 9 | src0
}

/// `v_lshl_or_b32 v<d>, s<s>, <by>, v<v>`.
fn v_lshl_or(d: u32, s: u32, by: u32, v: u32) -> [u32; 2] {
    [0b110101 << 26 | 0x36f << 16 | d, (256 + v) << 18 | (128 + by) << 9 | s]
}

/// A 2D image instruction `op` of v[4:7] at v[2:3], descriptor s[rsrc:rsrc+7].
fn image(op: u32, rsrc: u32) -> [u32; 2] {
    [0b111100 << 26 | op << 18 | 1 << 12 | 0xf << 8 | 1 << 3, 2 | 4 << 8 | (rsrc >> 2) << 16]
}
const IMAGE_LOAD: u32 = 0x00;
const IMAGE_STORE: u32 = 0x08;

/// `image_sample v[4:7], v[2:3], s[8:15], s[24:27]` (2D).
fn image_sample() -> [u32; 2] {
    [0b111100 << 26 | 0x20 << 18 | 0xf << 8 | 1 << 3, 2 | 4 << 8 | 2 << 16 | 6 << 21]
}

/// `ds_read_b32 v5, v2`.
const DS_READ: [u32; 2] = [0b110110 << 26 | 0x36 << 18, 5 << 24 | 2];

/// Its pixel into v2 (x) and v3 (y), for groups of 8 by 8 (a shift of 3).
fn pixel(shift: u32) -> Vec<u32> {
    vec![s_lshl(6, 4, shift), v_add(2, 6, 0), s_lshl(7, 5, shift), v_add(3, 7, 1)]
}

fn program(words: &[u32]) -> Program {
    let mut words = words.to_vec();
    words.push(S_ENDPGM);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    larp_shader::ir::build(&code, true, 16).expect("ir::build")
}

/// The SP3 text of `words` (followed by `s_endpgm`, which is left out).
fn text(words: &[u32]) -> Vec<String> {
    let code: Vec<u8> = words.iter().chain([&S_ENDPGM]).flat_map(|w| w.to_le_bytes()).collect();
    let mut out: Vec<String> = larp_shader::gfx10::decode(&code).expect("decode").iter().map(|i| i.text(true)).collect();
    assert_eq!(out.pop().as_deref(), Some("s_endpgm"));
    out
}

/// A tonemap's shape: load its pixel of one image, store it to another.
fn copy(shift: u32) -> Vec<u32> {
    let mut w = pixel(shift);
    w.extend(image(IMAGE_LOAD, 8));
    w.extend(image(IMAGE_STORE, 16));
    w
}

const EIGHT: [u32; 3] = [8, 8, 1];

#[test]
fn the_words_say_what_they_should() {
    assert_eq!(
        text(&copy(3)),
        [
            "s_lshl_b32 s6, s4, 3",
            "v_add_nc_u32 v2, s6, v0",
            "s_lshl_b32 s7, s5, 3",
            "v_add_nc_u32 v3, s7, v1",
            "image_load v[4:7], v[2:3], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm",
            "image_store v[4:7], v[2:3], s[16:23] dmask:0xf dim:SQ_RSRC_IMG_2D unorm",
        ]
    );
    assert_eq!(text(&v_lshl_or(2, 4, 3, 0)), ["v_lshl_or_b32 v2, s4, 3, v0"]);
    assert_eq!(text(&[v_add(2, 129, 2)]), ["v_add_nc_u32 v2, 1, v2"]);
    assert_eq!(text(&DS_READ), ["ds_read_b32 v5, v2"]);
    assert!(text(&image_sample())[0].starts_with("image_sample v[4:7], v[2:3], s[8:15], s[24:27]"));
    assert_eq!(text(&[S_BARRIER]), ["s_barrier"]);
}

#[test]
fn a_pixel_copy_is_pointwise() {
    assert_eq!(pointwise(&program(&copy(3)), &io(EIGHT)), Ok(()));
}

#[test]
fn an_or_of_disjoint_bits_is_the_pixel() {
    let mut w: Vec<u32> = v_lshl_or(2, 4, 3, 0).to_vec();
    w.extend(v_lshl_or(3, 5, 3, 1));
    w.extend(image(IMAGE_STORE, 16));
    assert_eq!(pointwise(&program(&w), &io(EIGHT)), Ok(()));
    // Groups of 16 lanes wide: bits 3 of the thread id and of the group's
    // shifted id meet.
    assert_eq!(pointwise(&program(&w), &io([16, 8, 1])), Err(Refusal::Address));
}

#[test]
fn a_neighbour_is_not_the_pixel() {
    let mut w = pixel(3);
    w.push(v_add(2, 129, 2)); // x + 1
    w.extend(image(IMAGE_LOAD, 8));
    assert_eq!(pointwise(&program(&w), &io(EIGHT)), Err(Refusal::Address));
}

#[test]
fn an_offset_from_user_data_is_not_the_pixel() {
    let mut w = pixel(3);
    w.push(v_add(2, 0, 2)); // x + s0
    w.extend(image(IMAGE_STORE, 16));
    assert_eq!(pointwise(&program(&w), &io(EIGHT)), Err(Refusal::Address));
}

#[test]
fn the_group_size_must_match_the_shift() {
    // x = 4·gid.x + tid.x on groups of 8: two threads per pixel, some
    // pixels none.
    assert_eq!(pointwise(&program(&copy(2)), &io(EIGHT)), Err(Refusal::Address));
}

#[test]
fn shared_memory_barriers_and_samples_are_refused() {
    let mut w = copy(3);
    w.extend(DS_READ);
    assert_eq!(pointwise(&program(&w), &io(EIGHT)), Err(Refusal::Shared));
    let mut w = copy(3);
    w.push(S_BARRIER);
    assert_eq!(pointwise(&program(&w), &io(EIGHT)), Err(Refusal::Barrier));
    let mut w = pixel(3);
    w.extend(image_sample());
    assert_eq!(pointwise(&program(&w), &io(EIGHT)), Err(Refusal::Sample));
}

#[test]
fn pointwise_pairs_of_one_group_size_fuse() {
    let a = program(&copy(3));
    let b = program(&copy(3));
    assert_eq!(fusable((&a, &io(EIGHT)), (&b, &io(EIGHT))), Ok(()));
    assert_eq!(fusable((&a, &io(EIGHT)), (&b, &io([16, 4, 1]))), Err(Refusal::Address));
    let mut blur = pixel(3);
    blur.push(v_add(2, 129, 2));
    blur.extend(image(IMAGE_LOAD, 8));
    let blur = program(&blur);
    assert_eq!(fusable((&a, &io(EIGHT)), (&blur, &io(EIGHT))), Err(Refusal::Address));
}

/// `s_mul_i32 s<d>, s<s>, <k>` (an inline constant up to 64).
fn s_mul(d: u32, s: u32, k: u32) -> u32 {
    0x8000_0000 | 0x26 << 23 | d << 16 | (128 + k) << 8 | s
}

/// `v_or_b32 v<d>, s<s>, v<v>`.
fn v_or(d: u32, s: u32, v: u32) -> u32 {
    0x1c << 25 | d << 17 | v << 9 | s
}

/// `v_add_nc_u32 v<d>, v<v>, s<s>` in the VOP3 form (the scalar second).
fn v_add_vop3(d: u32, v: u32, s: u32) -> [u32; 2] {
    [0b110101 << 26 | 0x125 << 16 | d, s << 9 | (256 + v)]
}

#[test]
fn an_or_is_a_sum_only_on_disjoint_bits() {
    assert_eq!(text(&[s_mul(6, 4, 12)]), ["s_mul_i32 s6, s4, 12"]);
    assert_eq!(text(&[v_or(2, 6, 0)]), ["v_or_b32 v2, s6, v0"]);
    // Groups of 12 by 12: 12·gid + tid is the pixel, 12·gid | tid is not
    // (12 = 0b1100 meets the thread id's bits).
    let twelve = [12, 12, 1];
    let mut sum = vec![s_mul(6, 4, 12), v_add(2, 6, 0), s_mul(7, 5, 12), v_add(3, 7, 1)];
    sum.extend(image(IMAGE_STORE, 16));
    assert_eq!(pointwise(&program(&sum), &io(twelve)), Ok(()));
    let mut or = vec![s_mul(6, 4, 12), v_or(2, 6, 0), s_mul(7, 5, 12), v_or(3, 7, 1)];
    or.extend(image(IMAGE_STORE, 16));
    assert_eq!(pointwise(&program(&or), &io(twelve)), Err(Refusal::Address));
}

#[test]
fn a_uniform_term_on_either_side_is_kept() {
    assert_eq!(text(&v_add_vop3(2, 2, 0)), ["v_add_nc_u32 v2, v2, s0"]);
    let mut w = pixel(3);
    w.extend(v_add_vop3(2, 2, 0)); // x + s0, the scalar second
    w.extend(image(IMAGE_STORE, 16));
    assert_eq!(pointwise(&program(&w), &io(EIGHT)), Err(Refusal::Address));
}

/// `s_store_dword s5, s[8:9], 0` (SMEM op 0x10, no offset register).
const S_STORE: [u32; 2] = [0x3d << 26 | 0x10 << 18 | 5 << 6 | 8 >> 1, 125 << 25];

/// `v_mov_b32 v<d>, s<s>`.
fn v_mov(d: u32, s: u32) -> u32 {
    0x3f << 25 | d << 17 | 1 << 9 | s
}

/// `v_readfirstlane_b32 s<d>, v<v>`.
fn v_readfirstlane(d: u32, v: u32) -> u32 {
    0x3f << 25 | d << 17 | 2 << 9 | (256 + v)
}

#[test]
fn scalar_stores_and_first_lanes() {
    assert_eq!(text(&S_STORE), ["s_store_dword s5, s[8:9], null"]);
    assert_eq!(text(&[v_mov(8, 0), v_readfirstlane(9, 8)]), ["v_mov_b32 v8, s0", "v_readfirstlane_b32 s9, v8"]);
    let mut w = copy(3);
    w.extend(S_STORE);
    assert_eq!(pointwise(&program(&w), &io(EIGHT)), Err(Refusal::Memory));
    // The first lane of a value every lane got from a scalar: no exchange.
    let mut w = copy(3);
    w.extend([v_mov(8, 0), v_readfirstlane(9, 8)]);
    assert_eq!(pointwise(&program(&w), &io(EIGHT)), Ok(()));
    // The first lane of the thread id: an exchange.
    let mut w = copy(3);
    w.push(v_readfirstlane(9, 0));
    assert_eq!(pointwise(&program(&w), &io(EIGHT)), Err(Refusal::Lanes));
}

#[test]
fn buffer_loads_pass_only_when_asked() {
    // buffer_load_dword v5, v2, s[8:11], 0 offen
    let load = [0x38 << 26 | 0x0C << 18 | 1 << 12, 0x80 << 24 | 2 << 16 | 5 << 8 | 2];
    assert_eq!(text(&load), ["buffer_load_dword v5, v2, s[8:11], 0 offen"]);
    let mut w = copy(3);
    w.extend(load);
    let p = program(&w);
    assert_eq!(pointwise(&p, &io(EIGHT)), Err(Refusal::Memory));
    assert_eq!(refusal_with(&p, &io(EIGHT), true), Ok(()));
}

#[test]
fn a_mask_of_a_uniform_condition_is_no_vote() {
    let s_cmp_eq_s0_0 = 0xBF00_0000 | 6 << 16 | 128 << 8;
    let s_cselect_exec = 0x8000_0000 | 0xa << 23 | 5 << 16 | 128 << 8 | 126;
    let s_and_vcc = 0x8000_0000 | 0xe << 23 | 106 << 16 | 5 << 8 | 126;
    assert_eq!(
        text(&[s_cmp_eq_s0_0, s_cselect_exec, s_and_vcc]),
        ["s_cmp_eq_u32 s0, 0", "s_cselect_b32 s5, exec_lo, 0", "s_and_b32 vcc_lo, exec_lo, s5"]
    );
    let mut w = copy(3);
    w.extend([s_cmp_eq_s0_0, s_cselect_exec, s_and_vcc]);
    assert_eq!(pointwise(&program(&w), &io(EIGHT)), Ok(()));
    // Whether any lane has VCC, made a value: a vote.
    let s_and_any = 0x8000_0000 | 0xe << 23 | 6 << 16 | 106 << 8 | 126;
    let s_cselect_all = 0x8000_0000 | 0xa << 23 | 5 << 16 | 128 << 8 | 193;
    assert_eq!(text(&[s_and_any, s_cselect_all]), ["s_and_b32 s6, exec_lo, vcc_lo", "s_cselect_b32 s5, -1, 0"]);
    let mut w = copy(3);
    w.extend([s_and_any, s_cselect_all]);
    assert_eq!(pointwise(&program(&w), &io(EIGHT)), Err(Refusal::Lanes));
}

#[test]
fn a_branch_on_a_uniform_mask_is_no_vote_and_on_a_compare_is() {
    let s_cmp_eq_s0_0 = 0xBF00_0000 | 6 << 16 | 128 << 8;
    let s_cselect_exec = 0x8000_0000 | 0xa << 23 | 5 << 16 | 128 << 8 | 126;
    let s_and_vcc = 0x8000_0000 | 0xe << 23 | 106 << 16 | 5 << 8 | 126;
    let s_cbranch_vccz = 0xBF86_0000;
    let v_cmp_gt_vcc = 0x7D88_0000;
    assert_eq!(text(&[s_cbranch_vccz, v_cmp_gt_vcc])[1], "v_cmp_gt_u32 vcc, s0, v0");
    let mut w = copy(3);
    w.extend([s_cmp_eq_s0_0, s_cselect_exec, s_and_vcc, s_cbranch_vccz]);
    assert_eq!(pointwise(&program(&w), &io(EIGHT)), Ok(()));
    let mut w = copy(3);
    w.extend([v_cmp_gt_vcc, s_cbranch_vccz]);
    assert_eq!(pointwise(&program(&w), &io(EIGHT)), Err(Refusal::Lanes));
}

#[test]
fn a_branch_on_a_compare_of_scalars_is_no_vote() {
    // v_cmp_gt_u32 vcc, s0, s1 (VOP3 form, op 0x0c4), then s_cbranch_vccz.
    let v_cmp_scalars = [0b110101 << 26 | 0x0c4 << 16 | 106, 1 << 9];
    assert_eq!(text(&v_cmp_scalars), ["v_cmp_gt_u32 vcc, s0, s1"]);
    let mut w = copy(3);
    w.extend(v_cmp_scalars);
    w.push(0xBF86_0000);
    assert_eq!(pointwise(&program(&w), &io(EIGHT)), Ok(()));
}
