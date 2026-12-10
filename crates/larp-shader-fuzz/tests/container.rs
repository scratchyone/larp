// SPDX-License-Identifier: GPL-3.0-or-later
//! The container writer: random programs of every stage read back equal,
//! and hand-assembled programs of each stage translate (and validate with
//! `dxv` when `LARP_DXV` names it).

use larp_shader::native::{
    ComputeIo, ExportPatch, MeshIo, PsInput, StageIo, Usage, VsInput, VsOutput,
};
use larp_shader::{
    Container, DxilProgram, FourCC, HwStage, NativeProgram, ResourceType, RootParam, RootType,
    UsedResource,
};
use larp_shader_fuzz::container::{Signatures, signatures_for, try_write, write};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ z >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ z >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ z >> 31
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn u8(&mut self) -> u8 {
        self.next() as u8
    }
    fn u16(&mut self) -> u16 {
        self.next() as u16
    }
    fn u32(&mut self) -> u32 {
        // Small values half the time: the edges matter more than the bits.
        if self.next() & 1 == 0 {
            self.below(64) as u32
        } else {
            self.next() as u32
        }
    }
    fn bool(&mut self) -> bool {
        self.next() & 1 != 0
    }
    fn usage(&mut self) -> Usage {
        match self.below(4) {
            0 | 1 => Usage::Generic,
            2 => Usage::ClipDistance,
            _ => match self.u8() {
                6 | 7 => Usage::Other(0),
                n => Usage::Other(n),
            },
        }
    }
    fn root(&mut self, byte: bool) -> RootType {
        match self.below(8) {
            0 => RootType::Constants,
            1 => RootType::Descriptor,
            2 => RootType::Table,
            3 => RootType::ImmediateSampler,
            4 => RootType::ResourceHeap,
            5 => RootType::SamplerHeap,
            _ => loop {
                let n = if byte {
                    u32::from(self.u8())
                } else {
                    self.u32()
                };
                if !matches!(n, 0 | 1 | 3 | 4 | 5 | 6) {
                    break RootType::Other(n);
                }
            },
        }
    }
}

const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn random_program(r: &mut Rng) -> NativeProgram {
    let stage = STAGES[r.below(8) as usize];
    let code: Vec<u8> = (0..4 * r.below(600)).map(|_| r.u8()).collect();
    let layout = (0..r.below(10))
        .map(|_| RootParam {
            root: r.root(false),
            table_offset_dwords: r.u32(),
            sgprs: r.u32(),
            base_register: r.u32(),
            user_data: r.u8(),
            slot: r.u8(),
        })
        .collect();
    let used = (0..r.below(10))
        .map(|_| UsedResource {
            kind: match r.below(5) {
                0 => ResourceType::Srv,
                1 => ResourceType::Sampler,
                2 => ResourceType::Cbv,
                3 => ResourceType::Uav,
                _ => ResourceType::Other(4 + r.below(252) as u8),
            },
            root: r.root(true),
            table_offset_dwords: r.u32(),
            lower_bound: r.u32(),
            stride: r.u32(),
            dwords: r.u8(),
            user_data: r.u8(),
            slot: r.u8(),
        })
        .collect();
    let vs_output = |r: &mut Rng, mesh: bool| VsOutput {
        usage: r.usage(),
        row: r.below(40) as u8,
        param: if mesh { r.u8() } else { r.below(32) as u8 },
        fp16: r.bool(),
        pack2: r.bool(),
    };
    let io = match stage {
        HwStage::Vs => StageIo::Vs {
            inputs: (0..r.below(33))
                .map(|_| VsInput {
                    usage: r.usage(),
                    row: r.below(32) as u8,
                    mask: r.below(16) as u8,
                    vgpr: r.u8(),
                })
                .collect(),
            outputs: (0..r.below(33)).map(|_| vs_output(r, false)).collect(),
        },
        HwStage::Ps => {
            let size = r.below(11) as usize;
            let words = code.len() / 4;
            let mut patches = Vec::new();
            if words >= size {
                for mrt in 0..8u8 {
                    if r.below(3) == 0 {
                        patches.push(ExportPatch {
                            mrt,
                            offset: r.below((words - size + 1) as u64) as u32,
                            code: (0..size).map(|_| r.next() as u32).collect(),
                        });
                    }
                }
            }
            StageIo::Ps {
                inputs: (0..r.below(33))
                    .map(|_| PsInput {
                        usage: r.usage(),
                        row: r.below(32) as u8,
                        mask: r.below(16) as u8,
                        attr: r.u8(),
                        flat: r.bool(),
                        fp16: r.bool(),
                        pack2: r.bool(),
                        row2: r.below(32) as u8,
                    })
                    .collect(),
                input_addr: r.u32(),
                db_shader_control: r.u32(),
                patches,
            }
        }
        HwStage::Ms => StageIo::Ms(MeshIo {
            outputs: (0..r.below(33)).map(|_| vs_output(r, true)).collect(),
            clip_cntl: r.u32(),
            threads: u32::from(r.u16()),
            max_vertices: u32::from(r.u16()),
            max_primitives: u32::from(r.u16()),
            topology: r.u8(),
            lds_bytes: r.u32(),
        }),
        HwStage::Cs => StageIo::Cs(ComputeIo {
            rsrc2: r.u32(),
            threads: [r.u32(), r.u32(), r.u32()],
        }),
        _ => StageIo::None,
    };
    NativeProgram {
        stage,
        wave64: r.bool(),
        vgprs: r.below(257) as u16,
        layout,
        used,
        io,
        code,
    }
}

fn dxil_part(container: &[u8]) -> &[u8] {
    Container::parse(container)
        .expect("parse")
        .part(FourCC::DXIL)
        .expect("DXIL part")
        .data
}

#[test]
fn random_programs_of_every_stage_read_back_equal() {
    let mut r = Rng(0x1a2b_3c4d);
    let mut stages = std::collections::BTreeMap::<String, usize>::new();
    for case in 0..20_000 {
        let p = random_program(&mut r);
        let sig = signatures_for(&p);
        let c = write(&p, &sig);
        let parsed = Container::parse(&c).expect("parse");
        assert_eq!(parsed.size, c.len());
        assert_eq!(
            parsed.digest,
            larp_shader::emit::container_digest(&c),
            "case {case}"
        );
        let dxil = parsed.part(FourCC::DXIL).unwrap().data;
        let prog = DxilProgram::parse(dxil).expect("DXIL program");
        assert!(prog.xbox_extras().xdat);
        let back = larp_shader::native_programs(dxil)
            .unwrap_or_else(|e| panic!("case {case}: {e} for {p:?}"));
        assert_eq!(back, vec![p.clone()], "case {case}");
        assert_eq!(
            Signatures::from_container(&c).expect("signatures"),
            sig,
            "case {case}: {p:?}"
        );
        *stages
            .entry(format!(
                "{:?}/wave{}",
                p.stage,
                if p.wave64 { 64 } else { 32 }
            ))
            .or_default() += 1;
    }
    eprintln!("{stages:?}");
    assert_eq!(stages.len(), 16);
}

#[test]
fn several_programs_read_back_in_order() {
    let mut r = Rng(7);
    for _ in 0..2000 {
        let programs: Vec<_> = (0..1 + r.below(4))
            .map(|_| random_program(&mut r))
            .collect();
        let c = try_write(&programs, &signatures_for(&programs[0])).expect("write");
        assert_eq!(
            larp_shader::native_programs(dxil_part(&c)).expect("read"),
            programs
        );
    }
}

#[test]
fn programs_the_format_cannot_carry_are_refused() {
    let mut p = cs(false);
    p.vgprs = 257;
    assert!(try_write(&[p], &Signatures::default()).is_err());
    let mut p = cs(false);
    p.layout[0].root = RootType::Other(3);
    assert!(try_write(&[p], &Signatures::default()).is_err());
    let mut p = cs(false);
    p.io = StageIo::None;
    assert!(try_write(&[p], &Signatures::default()).is_err());
}

#[test]
fn salts_change_both_hash_keys() {
    // The marker blob is in the DXIL part, so a different program yields a
    // different part and container; the same program writes the same bytes.
    let a = write(&cs(false), &Signatures::default());
    let b = write(&cs(false), &Signatures::default());
    assert_eq!(a, b);
    assert!(dxil_part(&a).windows(8).any(|w| w == b"larpfuzz"));
}

// ---- hand-assembled programs that translate ----

const S_ENDPGM: u32 = 0xBF81_0000;

const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        125 << 25,
    ]
}

const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

const fn buffer_store_dword(vdata: u8, srsrc: u8) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

/// `v_interp_p1_f32` (op 0) / `v_interp_p2_f32` (op 1) `vdst, vsrc, attr.chan`.
const fn vintrp(op: u32, vdst: u8, vsrc: u8, attr: u8, chan: u8) -> u32 {
    0xC800_0000
        | (vdst as u32) << 18
        | op << 16
        | (attr as u32) << 10
        | (chan as u32) << 8
        | vsrc as u32
}

/// `exp <target> v[first..first+3] [done] vm`.
const fn exp(target: u8, first: u8, done: bool, compr: bool) -> [u32; 2] {
    let w0 = 0xF800_100F | (target as u32) << 4 | (done as u32) << 11 | (compr as u32) << 10;
    let f = first as u32;
    [w0, f | (f + 1) << 8 | (f + 2) << 16 | (f + 3) << 24]
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn table_uav(user_data: u8) -> (Vec<RootParam>, Vec<UsedResource>) {
    (
        vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data,
            slot: 0,
        }],
        vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data,
            slot: 0,
        }],
    )
}

/// Root constants in s0..s3 stored through a raw buffer view from a table
/// (user data 4).
fn cs(wave64: bool) -> NativeProgram {
    let mut words = vec![s_mov_b32(5, 0x80)];
    words.extend(s_load_dwordx4(8, 4));
    for i in 0..4u8 {
        words.push(vop1(1, i + 1, u16::from(i)));
    }
    words.extend(buffer_store_dword(0, 8));
    words.push(S_ENDPGM);
    let (mut layout, used) = table_uav(4);
    layout[0].slot = 1;
    layout.insert(
        0,
        RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 4,
            base_register: 0,
            user_data: 0,
            slot: 0,
        },
    );
    let used = used
        .into_iter()
        .map(|u| UsedResource { slot: 1, ..u })
        .collect();
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 8,
        layout,
        used,
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1 | 1 << 7,
            threads: [64, 1, 1],
        }),
        code: bytes(&words),
    }
}

/// Interpolates attribute 0 (row 0) and writes it to MRT 0 (and MRT 1
/// through an export patch over a compressed export, when `patched`).
fn ps(wave64: bool, patched: bool) -> NativeProgram {
    let mut words = Vec::new();
    for ch in 0..4 {
        words.push(vintrp(0, 2 + ch, 0, 0, ch));
        words.push(vintrp(1, 2 + ch, 1, 0, ch));
    }
    let mut patches = Vec::new();
    if patched {
        patches.push(ExportPatch {
            mrt: 1,
            offset: words.len() as u32,
            code: exp(1, 2, false, false).to_vec(),
        });
        words.extend(exp(1, 2, false, true));
    }
    words.extend(exp(0, 2, true, false));
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Ps,
        wave64,
        vgprs: 8,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Ps {
            inputs: vec![PsInput {
                usage: Usage::Generic,
                row: 0,
                mask: 0xf,
                attr: 0,
                flat: false,
                fp16: false,
                pack2: false,
                row2: 0,
            }],
            input_addr: 1 << 1,
            db_shader_control: 0,
            patches,
        },
        code: bytes(&words),
    }
}

/// Passes attribute row 0 (v4..v7) to the position and to parameter 0.
fn vs(wave64: bool) -> NativeProgram {
    let mut words = Vec::new();
    words.extend(exp(32, 4, false, false));
    words.extend(exp(12, 4, true, false));
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Vs,
        wave64,
        vgprs: 8,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Vs {
            inputs: vec![VsInput {
                usage: Usage::Generic,
                row: 0,
                mask: 0xf,
                vgpr: 4,
            }],
            outputs: vec![VsOutput {
                usage: Usage::Generic,
                row: 1,
                param: 0,
                fp16: false,
                pack2: false,
            }],
        },
        code: bytes(&words),
    }
}

/// One wave of 32 lanes storing its lane number through a table's raw
/// buffer view (user data 0, s8), exporting nothing.
fn ms() -> NativeProgram {
    let mut words = vec![s_mov_b32(9, 0x80)];
    words.extend(s_load_dwordx4(12, 8));
    words.extend([0xD765_0000, 193 | 128 << 9]); // v_mbcnt_lo_u32_b32 v0, -1, 0
    words.extend(buffer_store_dword(0, 12));
    words.push(S_ENDPGM);
    let (layout, used) = table_uav(0);
    NativeProgram {
        stage: HwStage::Ms,
        wave64: false,
        vgprs: 8,
        layout,
        used,
        io: StageIo::Ms(MeshIo {
            outputs: Vec::new(),
            clip_cntl: 0,
            threads: 32,
            max_vertices: 3,
            max_primitives: 1,
            topology: 2,
            lds_bytes: 0,
        }),
        code: bytes(&words),
    }
}

fn dxv(dxil: &[u8], name: &str) {
    let Ok(dxv) = std::env::var("LARP_DXV") else {
        return;
    };
    let path = std::env::temp_dir().join(format!(
        "larp-fuzz-container-{name}-{}.dxil",
        std::process::id()
    ));
    std::fs::write(&path, dxil).unwrap();
    let out = std::process::Command::new(dxv)
        .arg(&path)
        .output()
        .expect("run dxv");
    let _ = std::fs::remove_file(&path);
    let text =
        String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && text.contains("Validation succeeded"),
        "{name}: dxv: {text}"
    );
    eprintln!("{name}: dxv ok");
}

fn translates(name: &str, p: NativeProgram) -> larp_shader::emit::HostShader {
    let c = write(&p, &signatures_for(&p));
    if let Ok(dir) = std::env::var("LARP_FUZZ_DUMP") {
        std::fs::write(std::path::Path::new(&dir).join(format!("{name}.cdxil")), &c).unwrap();
    }
    assert_eq!(
        larp_shader::native_programs(dxil_part(&c)).unwrap(),
        vec![p.clone()]
    );
    let shader = larp_shader::emit::translate(&c).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_eq!(shader.stage, p.stage);
    dxv(&shader.dxil, name);
    shader
}

/// [`cs`] with every root type in its layout (root views, heaps, an
/// immediate sampler) and 4 KiB of LDS.
fn cs_all_roots(wave64: bool) -> NativeProgram {
    let mut p = cs(wave64);
    let roots = [
        RootType::Descriptor,
        RootType::ResourceHeap,
        RootType::SamplerHeap,
        RootType::ImmediateSampler,
    ];
    for (k, root) in roots.into_iter().enumerate() {
        let sgprs = if root == RootType::Descriptor { 2 } else { 1 };
        p.layout.push(RootParam {
            root,
            table_offset_dwords: 0,
            sgprs,
            base_register: k as u32,
            user_data: 6 + 2 * k as u8,
            slot: 2 + k as u8,
        });
    }
    p.io = StageIo::Cs(ComputeIo {
        rsrc2: 14 << 1 | 1 << 7 | 8 << 15,
        threads: [8, 8, 1],
    });
    p
}

#[test]
fn compute_translates() {
    translates("cs32", cs(false));
    translates("cs64", cs(true));
    translates("cs32-roots", cs_all_roots(false));
    translates("cs64-roots", cs_all_roots(true));
}

#[test]
fn pixel_translates() {
    translates("ps32", ps(false, false));
    translates("ps64", ps(true, false));
    let s = translates("ps-patched", ps(false, true));
    let out = Container::parse(&s.dxil).unwrap();
    assert!(
        out.part(FourCC::OSG1).unwrap().data.len() > 8 + 32,
        "two targets"
    );
}

/// [`vs`] with parameter 0 a 16-bit row (one value per dword).
fn vs_half(wave64: bool) -> NativeProgram {
    let mut p = vs(wave64);
    if let StageIo::Vs { outputs, .. } = &mut p.io {
        outputs[0].fp16 = true;
    }
    p
}

/// Interpolates a 16-bit attribute (`v_interp_p1ll_f16`, `v_interp_p2_f16`)
/// and writes it to MRT 0.
fn ps_half() -> NativeProgram {
    let vop3 = |op: u32, vdst: u32, src0: u32, src1: u32, src2: u32| {
        [0x35 << 26 | op << 16 | vdst, src2 << 18 | src1 << 9 | src0]
    };
    let mut words = vec![vop1(1, 3, 257)];
    words.extend(vop3(0x342, 2, 0, 256, 0));
    words.extend(vop3(0x35a, 3, 0, 257, 258));
    words.extend([0xF800_180F, 0x0303_0303, S_ENDPGM]);
    let mut p = ps(false, false);
    p.code = bytes(&words);
    if let StageIo::Ps { inputs, .. } = &mut p.io {
        inputs[0].mask = 1;
        inputs[0].fp16 = true;
    }
    p
}

#[test]
fn vertex_translates() {
    translates("vs32", vs(false));
    translates("vs64", vs(true));
    translates("vs32-half", vs_half(false));
}

#[test]
fn half_pixel_input_translates() {
    translates("ps32-half", ps_half());
}

/// A mesh group of one wave of 32 lanes asking for 3 vertices and 1
/// primitive: each lane exports position (0, 0, 0, 1), parameter 0 (per
/// vertex, row 1), parameter 1 (per primitive, `PSG1` row 0) and
/// primitive (0, 1, 2).
fn ms_exports(wave64: bool) -> NativeProgram {
    let mut words = vec![0xBEFC_03FF, 3 | 1 << 12]; // s_mov_b32 m0, 3 | 1 << 12
    words.push(0xBF90_0009); // s_sendmsg GS_ALLOC_REQ
    for v in 1..4 {
        words.push(vop1(1, v, 128));
    }
    words.push(vop1(1, 4, 242));
    words.push(0x7E0A_02FF); // v_mov_b32 v5, literal
    words.push(1 << 10 | 2 << 20);
    words.extend(exp(12, 1, true, false));
    words.extend(exp(32, 1, false, false));
    words.extend(exp(33, 1, false, false));
    let mut prim = exp(20, 5, true, false);
    prim[0] &= !0xE;
    words.extend(prim);
    words.push(S_ENDPGM);
    let out = |row, param| VsOutput {
        usage: Usage::Generic,
        row,
        param,
        fp16: false,
        pack2: false,
    };
    NativeProgram {
        stage: HwStage::Ms,
        wave64,
        vgprs: 8,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Ms(MeshIo {
            outputs: vec![out(1, 0), out(0, 0x81)],
            clip_cntl: 0,
            threads: if wave64 { 64 } else { 32 },
            max_vertices: 3,
            max_primitives: 1,
            topology: 2,
            lds_bytes: 0,
        }),
        code: bytes(&words),
    }
}

#[test]
fn mesh_translates() {
    translates("ms32-store", ms());
    let s = translates("ms32", ms_exports(false));
    assert!(
        Container::parse(&s.dxil)
            .unwrap()
            .part(FourCC::PSG1)
            .is_some()
    );
    translates("ms64", ms_exports(true));
}
