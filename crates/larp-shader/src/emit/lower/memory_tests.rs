//! Title-memory page lookups shared by base (`bitcode::opt::MEM_GROUPS`, [`super::memory`]):
//! which accesses group, and that a grouped program does what the ungrouped one did on the
//! CPU interpreter (`bitcode::interp`), for synthetic GFX10 programs.

use super::super::bitcode::{Module, interp};
use super::super::shader::LAST_MODULE;
use super::Parts;
use super::memory;
use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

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

/// A GLOBAL-segment FLAT instruction with no scalar base: `op` (12 `global_load_dword`,
/// 13 `..x2`, 14 `..x4`, 28 `global_store_dword`), address VGPR pair `addr`, 12-bit offset.
const fn global(op: u32, vdst: u8, addr: u8, data: u8, offset: i16) -> [u32; 2] {
    [
        0x37 << 26 | op << 18 | 2 << 14 | (offset as u32 & 0xFFF),
        (vdst as u32) << 24 | 0x7D << 16 | (data as u32) << 8 | addr as u32,
    ]
}

/// A compute program that reads title memory at the address in root constants s1, s2
/// (copied to v1, v2), or at that address plus the thread's x id (`per_lane`), at offsets
/// 0, 64 (one dword each), 2040 (two dwords, which may cross a page) and stores at 8, then
/// stores what it read to the output view (table in s0).
fn program(per_lane: bool) -> NativeProgram {
    let mut words = vec![s_mov_b32(4, 0), s_mov_b32(5, 0x80)];
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    if per_lane {
        words.push(v_add_nc_u32(1, 1, 0));
    } else {
        words.push(v_mov_b32(1, 1));
    }
    words.push(v_mov_b32(2, 2));
    words.extend_from_slice(&global(12, 3, 1, 0, 0));
    words.extend_from_slice(&global(12, 4, 1, 0, 64));
    words.extend_from_slice(&global(13, 5, 1, 0, 2040));
    words.extend_from_slice(&global(28, 0, 1, 3, 8));
    for (k, v) in [3u8, 4, 5, 6].into_iter().enumerate() {
        words.extend_from_slice(&buffer_store_dword(v, 8, 4 * k as u16));
    }
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 1,
                slot: 1,
            },
        ],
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
            // three user SGPRs, thread ids in x
            rsrc2: 3 << 1,
            threads: [32, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `native` lowered with the default passes, plus `MEM_GROUPS` when `grouped`: the finished
/// module and the groups found.
fn lowered(native: &NativeProgram, grouped: bool) -> (Module, memory::Groups) {
    let opt = super::super::bitcode::opt::ALL;
    let passes = if grouped { opt | super::super::bitcode::opt::MEM_GROUPS } else { opt };
    super::super::with_shader_opt(passes, || {
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let stage_io = io::raise(&p, native).expect("io::raise");
        let scalar = res.scalar.iter().copied().collect();
        let groups = memory::group(&p, &memory::accesses(&p, &scalar));
        super::lower(&Parts {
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
        let module = LAST_MODULE.with(|m| m.borrow_mut().take()).expect("a finished module");
        (module, groups)
    })
}

/// Raw buffer loads in `m`: the program's own and the page-directory entries read.
fn raw_loads(m: &Module) -> usize {
    m.calls_named("dx.op.rawBufferLoad")
}

fn same_runs(old: &Module, new: &Module) {
    for seed in 0..256 {
        let (a, b) = if seed & 1 == 0 {
            (interp::run(old, seed, 10_000), interp::run(new, seed, 10_000))
        } else {
            (interp::run_narrow(old, seed, 10_000, 0xff), interp::run_narrow(new, seed, 10_000, 0xff))
        };
        assert!(a.finished && b.finished, "seed {seed}");
        assert_eq!(a.effects, b.effects, "seed {seed}");
    }
}

#[test]
fn accesses_from_one_base_share_two_page_lookups() {
    for per_lane in [false, true] {
        let native = program(per_lane);
        let (old, none) = lowered(&native, false);
        let (new, groups) = lowered(&native, true);
        assert_eq!(groups.groups.len(), 1, "per_lane {per_lane}");
        assert_eq!(groups.groups[0].accesses, 4);
        assert_eq!(groups.groups[0].base, 0);
        assert!(!groups.groups[0].uniform, "a base copied to VGPRs is not known to be uniform");
        // Four accesses and the two-dword read's second page: five lookups; grouped, the
        // group's two.
        let (a, b) = (raw_loads(&old), raw_loads(&new));
        assert_eq!(a - b, 3, "per_lane {per_lane}: {a} raw loads, grouped {b}");
        let _ = none;
        same_runs(&old, &new);
    }
}

#[test]
fn accesses_more_than_a_page_apart_group_apart() {
    let p = ir::build(&program(false).code, false, 8).expect("ir::build");
    let a = |offset: i64, site: usize| memory::Access {
        site: (0, site),
        part: 0,
        lo: ir::Value(1),
        hi: ir::Value(2),
        offset,
        bytes: 4,
    };
    let groups = memory::group(&p, &[a(0, 5), a(65_532, 6), a(65_533, 7), a(70_000, 8)]);
    assert_eq!(groups.groups.iter().map(|g| (g.base, g.accesses)).collect::<Vec<_>>(), vec![(0, 2), (65_533, 2)]);
}

const fn s_cmp_eq_u32(src0: u8, src1: u8) -> u32 {
    0xBF00_0000 | 0x06 << 16 | (src1 as u32) << 8 | src0 as u32
}

const fn s_cbranch_scc0(rel_dwords: i16) -> u32 {
    0xBF84_0000 | (rel_dwords as u16) as u32
}

const fn s_branch(rel_dwords: i16) -> u32 {
    0xBF82_0000 | (rel_dwords as u16) as u32
}

/// A compute program that stores v1 (root constant s1) through the view in the table at s0
/// at byte 0 where s1 is 0, else at byte 4: one descriptor used on two exclusive paths.
fn two_paths() -> NativeProgram {
    let mut words = vec![s_mov_b32(4, 0), s_mov_b32(5, 0x80)];
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    words.push(v_mov_b32(1, 1));
    words.push(s_cmp_eq_u32(1, 0x80));
    words.push(s_cbranch_scc0(3));
    words.extend_from_slice(&buffer_store_dword(1, 8, 0));
    words.push(s_branch(2));
    words.extend_from_slice(&buffer_store_dword(1, 8, 4));
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 1, slot: 1 },
        ],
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
        io: StageIo::Cs(ComputeIo { rsrc2: 2 << 1, threads: [32, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `native` lowered with the default passes plus `extra`: the finished module.
fn lowered_with(native: &NativeProgram, extra: u64) -> Module {
    super::super::with_shader_opt(super::super::bitcode::opt::ALL | extra, || {
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let stage_io = io::raise(&p, native).expect("io::raise");
        super::lower(&Parts {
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
        LAST_MODULE.with(|m| m.borrow_mut().take()).expect("a finished module")
    })
}

#[test]
fn a_descriptor_used_on_two_paths_is_one_handle() {
    let native = two_paths();
    let old = lowered_with(&native, 0);
    let new = lowered_with(&native, super::super::bitcode::opt::DESC_HOIST);
    let heaps = |m: &Module| m.calls_named("dx.op.createHandleFromHeap");
    let tables = |m: &Module| m.calls_named("dx.op.rawBufferLoad");
    // (the counts include what the clean-up left unused in the module's list)
    let (h, t) = ((heaps(&old), heaps(&new)), (tables(&old), tables(&new)));
    assert!(h.1 * 2 <= h.0 && t.1 * 2 <= t.0, "heap handles {h:?}, table entries read {t:?}");
    same_runs(&old, &new);
}
