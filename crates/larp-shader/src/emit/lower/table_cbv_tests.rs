//! Tables' constant views read through root constant buffer views
//! (`bitcode::opt::ROOT_CBV`, `SLOT_TABLE_CBVS`).

use crate::emit::{HostShader, SLOT_TABLE_CBVS, SLOT_TABLES, TABLE_CBVS_MOST, UserData};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

/// `s_load_dwordx4 s[dst:dst+3], s[base:base+1], offset`.
const fn s_load_dwordx4(dst: u8, base: u8, offset: u32) -> [u32; 2] {
    [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), 125 << 25 | offset]
}

/// `s_buffer_load_dword{,x2,x4}` (`op` 0x08, 0x09, 0x0A) of `s[base:base+3]` at a fixed
/// byte offset.
const fn s_buffer_load(op: u32, dst: u8, base: u8, offset: u32) -> [u32; 2] {
    [0x3D << 26 | op << 18 | (dst as u32) << 6 | (base as u32 >> 1), 125 << 25 | offset]
}

/// `s_buffer_load_dword` of `s[base:base+3]` at the byte offset in `soffset`.
const fn s_buffer_load_at(dst: u8, base: u8, soffset: u8) -> [u32; 2] {
    [0x3D << 26 | 0x08 << 18 | (dst as u32) << 6 | (base as u32 >> 1), (soffset as u32) << 25]
}

const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// `v_add_u32 vdst, src0, vsrc1`.
const fn v_add_u32(vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    0x25 << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

const fn buffer_store_dword(vdata: u8, srsrc: u8) -> [u32; 2] {
    [0x38 << 26 | 0x1C << 18, 0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8]
}

fn table(slot: u8, user_data: u32) -> RootParam {
    RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data, slot }
}

fn used(kind: ResourceType, slot: u8, user_data: u32, table_offset_dwords: u32) -> UsedResource {
    UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data,
        slot,
    }
}

/// A compute program that loads constant views from entries `entries` of the table of root
/// parameter 2 (user data `s6`), runs `reads` on them (`s[16 + 4k:]` holds entry k's view)
/// into `s60..`, sums `v0 = s60 + s61 + ...` and stores `v0` through the UAV of the table of
/// root parameter 1 (`s4`). Lowered with `bitcode::opt::ROOT_CBV` on or off.
fn lower(entries: &[u32], reads: &[u32], sums: u8, root_cbv: bool) -> super::Lowered {
    let mut words = vec![s_mov_b32(5, 0x80), s_mov_b32(7, 0x80)];
    words.extend_from_slice(&s_load_dwordx4(8, 4, 0));
    for (k, &entry) in entries.iter().enumerate() {
        words.extend_from_slice(&s_load_dwordx4(16 + 4 * k as u8, 6, entry * 32));
    }
    words.extend_from_slice(reads);
    words.push(vop1(0x001, 0, 60));
    for i in 1..sums {
        words.push(v_add_u32(0, 60 + u16::from(i), 0));
    }
    words.extend_from_slice(&buffer_store_dword(0, 8));
    words.push(S_ENDPGM);
    let mut used_views = vec![used(ResourceType::Uav, 1, 4, 0)];
    used_views.extend(entries.iter().map(|&e| used(ResourceType::Cbv, 2, 6, e * 8)));
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 4,
        layout: vec![table(1, 4), table(2, 6)],
        used: used_views,
        io: StageIo::Cs(ComputeIo { rsrc2: 7 << 1, threads: [1, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let stage_io = io::raise(&p, &native).expect("io::raise");
    super::TEST_ROOT_CBV.set(Some(root_cbv));
    let lowered = super::lower(&super::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &stage_io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    super::TEST_ROOT_CBV.set(None);
    lowered.expect("lower")
}

#[test]
fn fixed_reads_of_a_tables_constants_go_through_a_root_cbv() {
    // s_buffer_load_dwordx4 s[60:63] at 16 and s_buffer_load_dword s64 at 52 of entry 3's view.
    let mut reads = s_buffer_load(0x0A, 60, 16, 16).to_vec();
    reads.extend_from_slice(&s_buffer_load(0x08, 64, 16, 52));
    let on = lower(&[3], &reads, 5, true);
    assert_eq!(on.table_cbvs, [(2, 24)], "entry 3 of the table of root parameter 2: dword 24");
    assert!(on.root_cbvs.contains(&SLOT_TABLE_CBVS), "{:?}", on.root_cbvs);
    // Rows 1 and 3 of the view, as constant rows of the root view: no raw load of it.
    let rows: Vec<_> = on.table_cbv_rows.iter().flat_map(|(_, r)| r.iter().map(|&(row, add)| (row, add.is_none()))).collect();
    assert_eq!(rows, [(1, true), (3, true)], "{:?}", on.table_cbv_rows);
    assert_eq!(on.constant_reads, [(2, 24, 56, 0)]);

    let off = lower(&[3], &reads, 5, false);
    assert!(off.table_cbvs.is_empty());
    assert!(!off.root_cbvs.iter().any(|&s| s >= SLOT_TABLE_CBVS), "{:?}", off.root_cbvs);
    assert!(off.table_cbv_rows.is_empty());
    assert!(off.root_srvs.contains(&SLOT_TABLES), "read through the stage's lists");
    assert!(off.raw_loads > on.raw_loads, "raw loads: {} off, {} on", off.raw_loads, on.raw_loads);
    assert_eq!(off.constant_reads, on.constant_reads);
}

#[test]
fn off_the_translation_is_the_one_without_the_switch() {
    let reads = s_buffer_load(0x09, 60, 16, 8);
    let default = {
        let mut words = Vec::new();
        words.extend_from_slice(&reads);
        lower(&[1], &words, 2, false).dxil
    };
    // The test switch unset: `shader_opt` decides, and tests run without `LARP_OPT_ROOT_CBV`.
    assert_eq!(crate::emit::shader_opt() & crate::emit::bitcode::opt::ROOT_CBV, 0);
    assert_eq!(lower(&[1], &reads, 2, false).dxil, default);
    assert_ne!(lower(&[1], &reads, 2, true).dxil, default);
}

#[test]
fn reads_at_computed_offsets_stay_raw() {
    // s_buffer_load_dword s60 at the byte in s30, which the program takes from its user
    // data (an offset its code does not fix): no root view for it.
    let mut reads = vec![s_mov_b32(30, 4)];
    reads.extend_from_slice(&s_buffer_load_at(60, 16, 30));
    let user = lower(&[2], &reads, 1, true);
    assert!(user.table_cbvs.is_empty(), "{:?}", user.table_cbvs);
    assert!(user.raw_loads > 0);
}

#[test]
fn reads_past_64_kib_stay_raw() {
    // s_buffer_load_dword at byte 65536 and above: past what a constant buffer view shows.
    let reads = s_buffer_load(0x08, 60, 16, 0x1_0000);
    let on = lower(&[0], &reads, 1, true);
    assert!(on.table_cbvs.is_empty(), "{:?}", on.table_cbvs);
    assert!(on.raw_loads > 0);
    let reads = s_buffer_load(0x08, 60, 16, 0xFFFC);
    let on = lower(&[0], &reads, 1, true);
    assert_eq!(on.table_cbvs, [(2, 0)], "the last dword of 64 KiB");
}

#[test]
fn at_most_the_cap_of_views_and_the_same_place_once() {
    let entries: Vec<u32> = (0..10).collect();
    let mut reads = Vec::new();
    for k in 0..10u8 {
        reads.extend_from_slice(&s_buffer_load(0x08, 60 + k, 16 + 4 * k, 4 * u32::from(k)));
    }
    // A second read of entry 0's view: the same root view.
    reads.extend_from_slice(&s_buffer_load(0x08, 70, 16, 64));
    let on = lower(&entries, &reads, 11, true);
    assert_eq!(on.table_cbvs.len(), usize::from(TABLE_CBVS_MOST));
    let places: std::collections::BTreeSet<_> = on.table_cbvs.iter().collect();
    assert_eq!(places.len(), on.table_cbvs.len(), "each place once: {:?}", on.table_cbvs);
    assert!(on.raw_loads > 0, "views past the cap read raw");
    let slots: Vec<u8> = on.root_cbvs.iter().copied().filter(|&s| s >= SLOT_TABLE_CBVS).collect();
    assert_eq!(slots.len(), usize::from(TABLE_CBVS_MOST));
    assert!(slots.iter().all(|&s| s < SLOT_TABLE_CBVS + TABLE_CBVS_MOST));
    let lowered_cap = super::with_table_cbv_cap(3, || lower(&entries, &reads, 11, true));
    assert_eq!(lowered_cap.table_cbvs.len(), 3);
    assert_eq!(super::TABLE_CBV_CAP.get(), TABLE_CBVS_MOST, "the cap is put back");
}

fn shader(stage: HwStage, user: u32, cbvs: &[u8], srvs: &[u8]) -> HostShader {
    HostShader {
        stage,
        dxil: Vec::new(),
        user_data: (0..user)
            .map(|index| UserData { index, slot: 0, root: RootType::Constants, dword: index })
            .collect(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: cbvs.to_vec(),
        root_srvs: srvs.to_vec(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
        table_cbvs: Vec::new(),
    }
}

#[test]
fn root_dwords_count_constants_tables_and_views() {
    // 20 user-data dwords, the lists' table (one), two root views (two each), two root
    // constant buffer views of tables' constants (two each).
    let s = shader(HwStage::Ps, 20, &[SLOT_TABLE_CBVS, SLOT_TABLE_CBVS + 1], &[SLOT_TABLES, 253, 255]);
    assert_eq!(s.root_dwords(), 20 + 1 + 2 * 2 + 2 * 2);
    // Two graphics stages at their share fit D3D12's 64 dwords; a compute stage has them all.
    assert_eq!(2 * crate::emit::root_dwords_share(HwStage::Ps), 64);
    assert_eq!(crate::emit::root_dwords_share(HwStage::Ms), 32);
    assert_eq!(crate::emit::root_dwords_share(HwStage::Cs), 64);
}
