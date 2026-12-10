//! HOME-3114 RDNA2 MIMG audit: synthetic GCN programs for semantic mismatches between the
//! image lowering (`Lower::image`) and the RDNA2 ISA. Each test states the hardware rule it
//! checks; the ones that fail at the audited commit are `#[ignore]`d with the reason, so
//! `cargo test -- --ignored mimg_audit` shows the open bugs.

use super::int_image_load_tests::dxil_names;
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

const DIM_2D: u32 = 1;
const DIM_CUBE: u32 = 3;
const DIM_2D_ARRAY: u32 = 5;

const IMAGE_STORE: u32 = 0x08;
const IMAGE_GATHER4_L: u32 = 0x44;

/// A MIMG instruction (non-NSA): `op` (bit 7 in OPM), `dim`, `dmask`, VDATA, VADDR, the T#
/// at `srsrc` and the S# at `ssamp`.
const fn mimg(op: u32, dim: u32, dmask: u32, vdata: u32, vaddr: u32, srsrc: u32, ssamp: u32) -> [u32; 2] {
    [
        0x3C << 26 | (op & 0x7F) << 18 | (dmask & 0xF) << 8 | dim << 3 | op >> 7,
        (ssamp >> 2) << 21 | (srsrc >> 2) << 16 | vdata << 8 | vaddr,
    ]
}

/// `v_mov_b32 vN, <literal>`.
fn v_mov_lit(v: u32, k: u32) -> [u32; 2] {
    [0x7E00_02FF | v << 17, k]
}

/// A compute program: T# s[8:15] (an SRV, or a UAV with `uav`), S# s[16:19], the output
/// buffer s[20:23]; `body` then `buffer_store_dword v4, off, s[20:23], 0`.
fn lower_cs(uav: bool, body: &[u32]) -> Result<super::Lowered, String> {
    let root = |user_data, slot| RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot,
    };
    let range = |kind, table_offset_dwords, dwords, user_data, slot| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data,
        slot,
    };
    let mut words = vec![
        0xBE84_0300u32, // s_mov_b32 s4, s0
        0xBE85_0380,    // s_mov_b32 s5, 0
        0xBE86_0301,    // s_mov_b32 s6, s1
        0xBE87_0380,    // s_mov_b32 s7, 0
        0xF40C_0202,
        0xFA00_0000, // s_load_dwordx8 s[8:15], s[4:5], 0
        0xF408_0403,
        0xFA00_0000, // s_load_dwordx4 s[16:19], s[6:7], 0
        0xF408_0502,
        0xFA00_0040, // s_load_dwordx4 s[20:23], s[4:5], 64
    ];
    words.extend_from_slice(body);
    words.extend([0xE070_0000, 0x8005_0400, S_ENDPGM]); // buffer_store_dword v4
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![root(0, 0), root(1, 1)],
        used: vec![
            range(if uav { ResourceType::Uav } else { ResourceType::Srv }, 0, 8, 0, 0),
            range(ResourceType::Sampler, 0, 4, 1, 1),
            range(ResourceType::Uav, 16, 4, 0, 0),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).map_err(|e| format!("{e:?}"))?;
    let st = structure::structure(&p).map_err(|e| format!("{e:?}"))?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).map_err(|e| format!("{e:?}"))?;
    let stage_io = io::raise(&p, &native).map_err(|e| format!("{e:?}"))?;
    super::lower(&super::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &stage_io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .map_err(|e| format!("{e:?}"))
}

/// `image_gather4_l v[4:7], v[5:8], s[8:15], s[16:19] dmask:0x1` at `dim`: x, y, the
/// slice or face id, then the level (ISA 8.2.4, table 43: gather4_l on a 2D array or a
/// cube takes x, y, slice/face_id, lod).
fn gather4_l(dim: u32) -> Result<super::Lowered, String> {
    let mut body = Vec::new();
    for (v, k) in [(5, 0.25f32), (6, 0.25), (7, 0.0), (8, 3.0)] {
        body.extend(v_mov_lit(v, k.to_bits()));
    }
    body.extend(mimg(IMAGE_GATHER4_L, dim, 1, 4, 5, 8, 16));
    lower_cs(false, &body)
}

/// The gather at a level is read as texel loads only for 2D (`coords == 2 && spatial == 2`);
/// on a 2D array or a cube it falls to `textureGather`, which has no level operand, so the
/// title's lod (3.0 here) is dropped and level 0 is read: the same depth-pyramid bug the
/// 2D path's comment describes. Correct: refuse, or read the named level.
fn assert_gather4_l_keeps_its_level(dim: u32, what: &str) {
    if let Ok(l) = gather4_l(dim) {
        let names = dxil_names(&l.dxil);
        assert!(
            !names.iter().any(|n| n == "dx.op.textureGather.f32"),
            "{what}: gather4_l lowered to textureGather (level 0): {names:?}"
        );
    }
}

#[test]
#[ignore = "HOME-3114 bug: gather4_l on 2D arrays reads level 0"]
fn mimg_audit_gather4_l_on_a_2d_array_does_not_drop_its_level() {
    assert_gather4_l_keeps_its_level(DIM_2D_ARRAY, "2D array");
}

#[test]
#[ignore = "HOME-3114 bug: gather4_l on cubes reads level 0"]
fn mimg_audit_gather4_l_on_a_cube_does_not_drop_its_level() {
    assert_gather4_l_keeps_its_level(DIM_CUBE, "cube");
}

/// The 2D case is read at the level (control for the test above).
#[test]
fn mimg_audit_gather4_l_on_2d_reads_texels_at_the_level() {
    let l = gather4_l(DIM_2D).expect("lower");
    let names = dxil_names(&l.dxil);
    assert!(!names.iter().any(|n| n == "dx.op.textureGather.f32"), "{names:?}");
    assert!(names.iter().any(|n| n == "dx.op.textureLoad.f32"), "{names:?}");
}

/// `image_store v[0:3], v[5:6], s[8:15] dmask:0xf` of integers (`v_cvt_u32_f32`): the ISA
/// passes the VGPR bits to the format (8.2.5 "Writes"), so an R32_UINT target gets the
/// integers. The lowering always declares the UAV F32 (0x409) and calls
/// `textureStore.f32` with the bits as floats, which on a UINT view is the type mismatch
/// `image_load_read_as_int` fixes for loads (VUID-vkCmdDraw-None-08611 under vkd3d-proton,
/// undefined on D3D12). Correct: an integer store (`textureStore.i32`) when the data is
/// integer.
#[test]
#[ignore = "HOME-3114 bug: integer image stores are emitted as textureStore.f32"]
fn mimg_audit_an_integer_image_store_is_not_a_float_store() {
    let mut body = Vec::new();
    for (v, k) in [(5u32, 1u32), (6, 2)] {
        body.extend(v_mov_lit(v, k));
    }
    for v in 0..4u32 {
        body.extend(v_mov_lit(10 + v, (7.0f32 + v as f32).to_bits()));
        // v_cvt_u32_f32 vN, v(10+N)
        body.push(0x7E00_0000 | v << 17 | 0x07 << 9 | (256 + 10 + v));
    }
    body.extend(mimg(IMAGE_STORE, DIM_2D, 0xF, 0, 5, 8, 0));
    body.extend(v_mov_lit(4, 0));
    let l = lower_cs(true, &body).expect("lower");
    let names = dxil_names(&l.dxil);
    assert!(
        !names.iter().any(|n| n == "dx.op.textureStore.f32"),
        "integer data stored as floats: {names:?}"
    );
}
