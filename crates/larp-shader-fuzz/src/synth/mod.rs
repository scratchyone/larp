//! The generator: random but valid console programs whose opcode, operand,
//! control-flow, wave-op, memory and stage statistics follow a [`Profile`].
//!
//! Programs are built the way the console's compiler lays them out:
//! descriptors loaded from root tables in a prologue, structured control
//! flow through EXEC masks (`s_and_saveexec` / `s_cbranch_execz` /
//! `s_or_b64 exec`), uniform branches on SCC or VCC, loops that end per
//! lane through a break mask, and an epilogue that stores every live value
//! so that any difference between two translations is observable.
//!
//! Every register a program reads is written first (in the prologue), every
//! loop is bounded, and every memory access stays inside the bounds written
//! to the program's [`Meta`].

pub mod asm;

use std::collections::BTreeMap;

use larp_shader::gfx10::Encoding;
use larp_shader::native::{ComputeIo, StageIo};
use larp_shader::{HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource};

use crate::profile::Profile;
use asm::*;

/// splitmix64.
#[derive(Debug, Clone)]
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: u64) -> u64 {
        if n == 0 { 0 } else { self.next() % n }
    }
    pub fn chance(&mut self, p: f64) -> bool {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64 <= p
    }
    pub fn pick<'a, T>(&mut self, xs: &'a [T]) -> &'a T {
        &xs[self.below(xs.len() as u64) as usize]
    }
    pub fn weighted<'a, T>(&mut self, xs: &'a [(T, u64)]) -> &'a T {
        let total: u64 = xs.iter().map(|x| x.1).sum();
        let mut r = self.below(total.max(1));
        for (x, w) in xs {
            if r < *w {
                return x;
            }
            r -= w;
        }
        &xs[0].0
    }
    pub fn u32(&mut self) -> u32 {
        self.next() as u32
    }
}

/// What a program needs from the world that runs it (written as a sidecar).
#[derive(Debug, Clone, Default)]
pub struct Meta {
    pub fields: BTreeMap<String, String>,
}

impl Meta {
    pub fn set(&mut self, k: &str, v: impl ToString) {
        self.fields.insert(k.into(), v.to_string());
    }
    pub fn to_text(&self) -> String {
        self.fields.iter().map(|(k, v)| format!("{k}={v}\n")).collect()
    }
}

/// The weights the generator draws from, per stage.
#[derive(Debug, Clone)]
pub struct Weights {
    /// Filler ALU opcodes by name.
    pub alu: Vec<(&'static str, u64)>,
    /// Memory opcodes by name.
    pub mem: Vec<(&'static str, u64)>,
    /// Share of instructions that are memory ops, branches and wave ops.
    pub mem_rate: f64,
    pub vop3_rate: f64,
    pub literal_rate: f64,
    pub const_rate: f64,
    pub sgpr_rate: f64,
    pub neg_rate: f64,
    pub abs_rate: f64,
    pub clamp_rate: f64,
    pub omod_rate: f64,
    pub dpp_rate: f64,
    pub sdwa_rate: f64,
    pub wave64_rate: f64,
    pub loops: Vec<(u64, u64)>,
    pub loop_depth: Vec<(u64, u64)>,
    pub branches: Vec<(&'static str, u64)>,
    pub sizes: Vec<(u64, u64)>,
    pub image_dims: Vec<(u8, u64)>,
    pub threads: Vec<([u32; 3], u64)>,
    /// `v_cmpx_*` by name.
    pub cmpx: Vec<(&'static str, u64)>,
    /// Conditional branches per instruction.
    pub branch_rate: f64,
    /// `s_nop` per instruction.
    pub nop_rate: f64,
    /// Wave (cross-lane) operations per instruction; none where the
    /// profile's stage has none.
    pub wave_rate: f64,
    /// Per-lane selects (`v_cndmask_b32`) and carry chains per instruction.
    pub select_rate: f64,
    pub carry_rate: f64,
    /// An upper bound on the size bucket (`FUZZ_MAX_SIZE`).
    pub max_size: Option<u64>,
}

/// The names that only the generator's own idioms emit (control flow, EXEC,
/// lane exchange, program end) or that need a context the filler can't give.
fn idiom_only(name: &str) -> bool {
    let pre = |p: &str| name.starts_with(p);
    pre("s_cbranch")
        || pre("s_branch")
        || pre("s_endpgm")
        || pre("s_setpc")
        || pre("s_getpc")
        || pre("s_swappc")
        || pre("s_sendmsg")
        || pre("s_waitcnt")
        || pre("s_barrier")
        || pre("s_setreg")
        || pre("s_getreg")
        || pre("s_inst_prefetch")
        || pre("s_nop")
        || pre("s_sleep")
        || pre("s_icache")
        || pre("s_trap")
        || pre("s_ttrace")
        || pre("s_set_gpr")
        || pre("s_round_mode")
        || pre("s_denorm_mode")
        || pre("s_movrel")
        || pre("s_rfe")
        || pre("s_code_end")
        || pre("s_version")
        || pre("s_clause")
        || pre("s_setprio")
        || pre("s_setkill")
        || pre("s_decperflevel")
        || pre("s_incperflevel")
        || pre("s_wakeup")
        || pre("s_subvector")
        || pre("s_cmov")
        || pre("s_cselect")
        || pre("s_addc")
        || pre("s_subb")
        || pre("s_bitreplicate")
        || pre("s_bitcmp")
        || pre("s_setvskip")
        || pre("s_set_")
        || pre("s_wqm")
        || pre("s_quadmask")
        || pre("s_abs")
        || name.contains("saveexec")
        || name.contains("wrexec")
        || pre("v_readlane")
        || pre("v_readfirstlane")
        || pre("v_writelane")
        || pre("v_permlane")
        || pre("v_movrel")
        || pre("v_swaprel")
        || pre("v_interp")
        || pre("v_cmpx")
        || pre("v_nop")
        || pre("v_clrexcp")
        || pre("v_pipeflush")
        || pre("v_mbcnt")
        || pre("v_madmk")
        || pre("v_madak")
        || pre("v_fmamk")
        || pre("v_fmaak")
        || pre("v_add_co_ci")
        || pre("v_sub_co_ci")
        || pre("v_subrev_co_ci")
        || pre("v_cndmask")
        || pre("v_div_fmas")
        || pre("v_div_scale")
        || pre("v_div_fixup")
        || pre("v_trig_preop")
        || pre("v_mov_b64")
}

fn is_mem(name: &str) -> bool {
    ["s_load", "s_buffer_load", "buffer_", "tbuffer_", "image_", "ds_", "global_", "flat_", "scratch_"]
        .iter()
        .any(|p| name.starts_with(p))
}

fn source_all(p: &Profile, st: &str, interned: &dyn Fn(&str) -> Option<&'static str>) -> Vec<(&'static str, u64)> {
    p.under(&format!("op/{st}")).filter_map(|(k, v)| interned(k).map(|n| (n, v))).collect()
}

impl Weights {
    /// Weights following `p` for stage `st` (`cs`, `ps`, ...), or generic
    /// ones (every opcode alike) when `p` is empty.
    pub fn from_profile(p: &Profile, st: &str) -> Weights {
        let known: Vec<&'static str> = asm::opcodes().iter().map(|x| x.2).collect();
        let interned = |n: &str| known.iter().copied().find(|k| *k == n);
        let mut alu = Vec::new();
        let mut mem = Vec::new();
        let ops: Vec<(String, u64)> = p.under(&format!("op/{st}")).map(|(k, v)| (k.to_string(), v)).collect();
        let generic = ops.is_empty();
        let source: Vec<(&'static str, u64)> = if generic {
            known.iter().map(|&n| (n, 1)).collect()
        } else {
            ops.iter().filter_map(|(k, v)| interned(k).map(|n| (n, *v))).collect()
        };
        for (n, w) in source {
            if is_mem(n) {
                mem.push((n, w));
            } else if !idiom_only(n) && !n.contains("_f64") && encoding_of(n).is_some() {
                alu.push((n, w));
            }
        }
        // Rare opcodes get a floor so a few hundred programs still reach them.
        let floor = |v: &mut Vec<(&'static str, u64)>| {
            let total: u64 = v.iter().map(|x| x.1).sum();
            let min = (total / 2000).max(1);
            for x in v.iter_mut() {
                x.1 = x.1.max(min);
            }
        };
        floor(&mut alu);
        floor(&mut mem);
        let rate = |num: &str, den: &str| {
            let d = p.get(den);
            if d == 0 { None } else { Some(p.get(num) as f64 / d as f64) }
        };
        let insts = p.get(&format!("insts/{st}")).max(1);
        let valu_src: u64 = p.under("operand/valu").map(|x| x.1).sum::<u64>().max(1);
        let frac = |k: &str| p.under("operand/valu").filter(|(n, _)| n.starts_with(k)).map(|x| x.1).sum::<u64>() as f64 / valu_src as f64;
        let mem_ops: u64 = mem.iter().map(|x| x.1).sum();
        let bucketed = |prefix: &str| -> Vec<(u64, u64)> {
            let v: Vec<(u64, u64)> = p.under(prefix).filter_map(|(k, v)| k.parse().ok().map(|k| (k, v))).collect();
            v
        };
        let vop: u64 = ["Vop1", "Vop2", "Vopc", "Vop3"].iter().map(|e| p.get(&format!("enc/{st}/{e}"))).sum();
        Weights {
            mem_rate: if generic { 0.12 } else { (mem_ops as f64 / insts as f64).clamp(0.02, 0.4) },
            vop3_rate: if vop == 0 { 0.3 } else { p.get(&format!("enc/{st}/Vop3")) as f64 / vop as f64 },
            literal_rate: if generic { 0.1 } else { frac("literal") },
            const_rate: if generic { 0.2 } else { frac("const") },
            sgpr_rate: if generic { 0.25 } else { frac("sgpr") },
            neg_rate: rate("mod/neg", &format!("enc/{st}/Vop3")).unwrap_or(0.1).min(0.5),
            abs_rate: rate("mod/abs", &format!("enc/{st}/Vop3")).unwrap_or(0.05).min(0.5),
            clamp_rate: rate("mod/clamp", &format!("enc/{st}/Vop3")).unwrap_or(0.05).min(0.5),
            omod_rate: 0.01,
            dpp_rate: rate("dpp/dpp8", &format!("insts/{st}")).map_or(0.003, |r| (r * 4.0).min(0.02)),
            sdwa_rate: 0.004,
            wave64_rate: rate(&format!("wave/{st}/64"), &format!("stage/{st}")).unwrap_or(0.5),
            loops: bucketed(&format!("cfg/{st}/loops")),
            loop_depth: bucketed(&format!("cfg/{st}/loop_depth")),
            branches: p
                .under("cfg/branch")
                .filter_map(|(k, v)| interned(k).map(|n| (n, v)))
                .collect(),
            sizes: bucketed(&format!("size/{st}")),
            image_dims: p.under("image/dim").filter_map(|(k, v)| k.parse().ok().map(|k| (k, v))).collect(),
            threads: p
                .under("io/cs/threads")
                .filter_map(|(k, v)| {
                    let d: Vec<u32> = k.split('x').filter_map(|x| x.parse().ok()).collect();
                    (d.len() == 3).then(|| ([d[0], d[1], d[2]], v))
                })
                .collect(),
            cmpx: {
                let mut v: Vec<(&'static str, u64)> = source_all(p, st, &interned).into_iter().filter(|(n, _)| n.starts_with("v_cmpx_") && !n.contains("class")).collect();
                if v.is_empty() {
                    v = known.iter().copied().filter(|n| n.starts_with("v_cmpx_") && (n.ends_with("_f32") || n.ends_with("_u32") || n.ends_with("_i32"))).map(|n| (n, 1)).collect();
                }
                v
            },
            branch_rate: if generic { 0.03 } else { (p.under("cfg/branch").map(|x| x.1).sum::<u64>() as f64 / p.counts.iter().filter(|(k, _)| k.starts_with("insts/")).map(|x| *x.1).sum::<u64>().max(1) as f64).clamp(0.005, 0.1) },
            wave_rate: if generic {
                0.03
            } else {
                let n: u64 = ["v_readfirstlane_b32", "v_readlane_b32", "v_writelane_b32", "v_mbcnt_lo_u32_b32", "ds_swizzle_b32", "ds_bpermute_b32", "v_permlane16_b32", "v_permlanex16_b32"]
                    .iter()
                    .map(|n| p.get(&format!("op/{st}/{n}")))
                    .sum();
                (n as f64 / insts as f64 * 4.0).min(0.03)
            },
            select_rate: if generic { 0.03 } else { (p.get(&format!("op/{st}/v_cndmask_b32")) as f64 / insts as f64).min(0.1) },
            carry_rate: if generic { 0.005 } else { ((p.get(&format!("op/{st}/v_add_co_ci_u32")) + p.get(&format!("op/{st}/v_sub_co_ci_u32")) + p.get(&format!("op/{st}/v_subrev_co_ci_u32"))) as f64 / insts as f64).min(0.02) },
            nop_rate: if generic { 0.01 } else { (p.get(&format!("op/{st}/s_nop")) as f64 / insts as f64).min(0.1) },
            max_size: std::env::var("FUZZ_MAX_SIZE").ok().and_then(|v| v.parse().ok()),
            alu,
            mem,
        }
    }
}

// ---- register plan (compute) --------------------------------------------------

/// User SGPRs of a compute program: UAV table, SRV table, 4 root constants,
/// a root UAV address (2 SGPRs); then the group id.
const S_UAV_TABLE: u16 = 0;
const S_SRV_TABLE: u16 = 1;
const S_CONST: u16 = 2;
const S_ROOT_UAV: u16 = 6;
const USER_SGPRS: u16 = 8;
const S_TGID: u16 = 8;
/// Descriptors, 32 bytes apart in their tables (the console's descriptor
/// size: larp maps byte b of a table to slot b / 32). UAV table: raw
/// outputs (0), raw scratch (32), typed (64), image (96, 8 dwords). SRV
/// table: raw (0), CBV (32), image (64, 8 dwords), typed (96), structured
/// stride 16 (128), 4 raw picked per lane (160, 192, 224, 256).
const S_UAV0: u16 = 12;
const S_UAV1: u16 = 16;
const S_SRV0: u16 = 20;
const S_CBV: u16 = 24;
const S_IMG: u16 = 28; // 8 dwords
const S_SAMP: u16 = 36;
const S_TPTR: u16 = 40; // s[40:41] UAV table, s[42:43] SRV table
const S_SRVT: u16 = 44;
const S_SRVS: u16 = 48;
const S_UAVT: u16 = 52;
const S_UIMG: u16 = 56; // 8 dwords
const SRV_PICKED_BYTES: u32 = 160;
/// Scalar data pool; lane masks (pairs); EXEC saves (pairs); loop counters.
const S_POOL: std::ops::Range<u16> = 64..80;
/// A descriptor picked in a waterfall loop.
const S_PICKED: u16 = 80;
const S_MASK: std::ops::Range<u16> = 84..92;
const S_SAVE: u16 = 92;
const S_SAVE_END: u16 = 100;
const S_LOOP: u16 = 100;
const S_PICK: u16 = 103;
/// VGPRs: v0 thread id, v1 byte address (id * 4), v2..v5 loop counters,
/// v6 a 16-byte slot address (id * 16) for stores, v7 the root UAV's read
/// address (8192 + id * 4); the pool; a sink for results nothing reads.
const V_TID: u16 = 0;
const V_ADDR: u16 = 1;
const V_SLOT: u16 = 6;
const V_GADDR: u16 = 7;
/// Pixel programs: copies of the barycentrics (i, j) and the coordinates
/// implicit-derivative samples read, made while whole quads run; the WQM
/// EXEC save; the primitive mask SGPR.
const V_I_COPY: u16 = 40;
const V_J_COPY: u16 = 41;
const V_COORD: u16 = 42;
const S_WQM_SAVE: u16 = 104;
const S_PRIM_MASK: u16 = 8;
const V_POOL: u16 = 8;

/// Whether `name` reads float sources (so source modifiers apply), and
/// whether it writes a float (so clamp and omod apply).
fn float_types(name: &str) -> (bool, bool) {
    let is_f = |t: &str| t.starts_with('f') || t == "legacy";
    let parts: Vec<&str> = name.split('_').collect();
    if name.starts_with("v_cvt_") && parts.len() >= 4 {
        let dst = parts[2];
        let src = parts[parts.len() - 1];
        return (is_f(src) || src.starts_with("f"), is_f(dst) && !name.starts_with("v_cvt_pk"));
    }
    let f = name.contains("_f16") || name.contains("_f32") || name.contains("_f64") || name.contains("legacy");
    let int_out = name.starts_with("v_cmp") || name.starts_with("v_frexp_exp") || name.contains("class");
    (f, f && !int_out)
}

/// Sources of a float op that take modifiers (the rest are integers).
fn float_srcs(name: &str, n: usize) -> usize {
    if name.contains("class") || name.contains("ldexp") || name.starts_with("v_cvt_pk") || name.contains("frexp") || name.contains("trig") {
        1
    } else {
        n
    }
}

/// Generator state for one program.
pub struct Gen<'w> {
    pub rng: Rng,
    pub w: &'w Weights,
    pub a: Asm,
    pub wave64: bool,
    pub stage: HwStage,
    pub vpool: u16,
    pub lds_bytes: u32,
    save_top: u16,
    loop_vgpr_top: u16,
    depth: u32,
    loop_depth: u32,
    budget: i64,
    /// Chance per step of a control-flow region, and of it being a loop.
    cf_rate: f64,
    loop_share: f64,
    /// Label of the constant table appended after the code, once used.
    const_table: Option<u32>,
    /// Pixel programs: interpolated inputs.
    interp_inputs: u8,
    /// The SRV image's dimension (`dim` field: 0 1D, 1 2D, 2 3D, 3 cube,
    /// 4 1D array, 5 2D array).
    image_dim: u8,
    /// Opcodes emitted, for coverage.
    pub emitted: BTreeMap<&'static str, u64>,
    pub meta: Meta,
}

impl<'w> Gen<'w> {
    fn note(&mut self, name: &'static str) {
        *self.emitted.entry(name).or_default() += 1;
    }
    fn mask_dw(&self) -> u8 {
        if self.wave64 { 2 } else { 1 }
    }
    fn b(&self, base32: &'static str, base64: &'static str) -> &'static str {
        if self.wave64 { base64 } else { base32 }
    }
    fn v(&mut self) -> u16 {
        V_POOL + self.rng.below(u64::from(self.vpool)) as u16
    }
    /// An even-aligned VGPR pair (or quad) start in the pool.
    fn v_aligned(&mut self, n: u16) -> u16 {
        let slots = (self.vpool / n).max(1);
        V_POOL + n * self.rng.below(u64::from(slots)) as u16
    }
    /// The sink: VGPRs whose values nothing reads (racy results).
    fn sink(&self) -> u16 {
        V_POOL + self.vpool
    }
    fn s(&mut self) -> u16 {
        S_POOL.start + self.rng.below(u64::from(S_POOL.end - S_POOL.start)) as u16
    }
    /// A lane-mask SGPR (a pair in wave64).
    fn m(&mut self) -> u16 {
        let pairs = (S_MASK.end - S_MASK.start) / 2;
        S_MASK.start + 2 * self.rng.below(u64::from(pairs)) as u16
    }
    fn s_aligned(&mut self, n: u16) -> u16 {
        let len = S_POOL.end - S_POOL.start;
        S_POOL.start + n * self.rng.below(u64::from(len / n)) as u16
    }
    fn literal_or_const(&mut self, float: bool) -> (u16, Option<u32>) {
        if self.rng.chance(self.w.const_rate / (self.w.const_rate + self.w.literal_rate).max(1e-9)) {
            if float && self.rng.chance(0.6) {
                (*self.rng.pick(&FLOATS), None)
            } else {
                (int(self.rng.below(81) as i32 - 16), None)
            }
        } else {
            let v = if float {
                *self.rng.pick(&[
                    0x3f80_0000u32,
                    0xbf00_0000,
                    0x4f7f_fffe,
                    0x3e9a_209b,
                    0x7f80_0000,
                    0xff80_0000,
                    0x7fc0_0000,
                    0x0000_0001,
                    0x8000_0000,
                    0x4b80_0000,
                    0x3c23_d70a,
                ])
            } else {
                *self.rng.pick(&[0x0000_ffffu32, 0x00ff_00ff, 0x8000_0000, 0x7fff_ffff, 0x0001_0000, 0x1f, 0x3ff, 0xdead_beef])
            };
            (LITERAL, Some(if self.rng.chance(0.3) { self.rng.u32() } else { v }))
        }
    }

    /// A source operand of `dwords` for a VALU op; `vgpr_only` for VOP2 src1.
    fn valu_src(&mut self, dwords: u8, float: bool, allow_lit: bool, lit: &mut Option<u32>) -> u16 {
        let r = (self.rng.next() >> 11) as f64 / (1u64 << 53) as f64;
        let cut_s = self.w.sgpr_rate;
        let cut_c = cut_s + self.w.const_rate + if allow_lit && lit.is_none() { self.w.literal_rate } else { 0.0 };
        if r < cut_s {
            sgpr(if dwords > 1 { self.s_aligned(2) } else { self.s() })
        } else if r < cut_c {
            let (code, l) = self.literal_or_const(float);
            if code == LITERAL {
                if !allow_lit || lit.is_some() || dwords > 1 {
                    return int(1);
                }
                *lit = l;
            }
            code
        } else {
            vgpr(if dwords > 1 { self.v_aligned(2) } else { self.v() })
        }
    }

    /// One filler ALU instruction drawn from the profile.
    fn alu(&mut self) {
        let name = *self.rng.weighted(&self.w.alu);
        let Some(enc) = encoding_of(name) else { return };
        let float = float_types(name).0;
        if name.starts_with("v_fmaak") || name.starts_with("v_madak") || name.starts_with("v_fmamk") || name.starts_with("v_madmk") {
            let (d, s0, s1) = (self.v(), vgpr(self.v()), self.v());
            let k = *self.rng.pick(&[0x3f00_0000u32, 0xbea1_7b0f, 0x3efa_2a2c, 0x4000_0000]);
            self.a.w(&[vop2(name, d, s0, s1), k]);
            self.note(name);
            return;
        }
        match enc {
            Encoding::Sop2 | Encoding::Sop1 | Encoding::Sopc => self.salu(enc, name),
            Encoding::Sopk => self.sopk(name),
            Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc | Encoding::Vop3 => self.valu(enc, name, float),
            Encoding::Vop3p => self.vop3p(name),
            _ => {}
        }
    }

    fn salu(&mut self, enc: Encoding, name: &'static str) {
        let Some(sh) = salu_shape(enc, name) else { return };
        if sh.src.iter().any(|&d| d > 2) || sh.dst > 2 {
            return;
        }
        let mut lit = None;
        let mut src = [0u16; 2];
        for (i, &d) in sh.src.iter().enumerate() {
            src[i] = if self.rng.chance(self.w.const_rate + self.w.literal_rate) {
                let (c, l) = self.literal_or_const(false);
                if c == LITERAL && (lit.is_some() || d > 1) {
                    int(3)
                } else {
                    if c == LITERAL {
                        lit = l;
                    }
                    c
                }
            } else {
                sgpr(if d > 1 { self.s_aligned(2) } else { self.s() })
            };
        }
        let dst = if sh.dst > 1 { self.s_aligned(2) } else { self.s() };
        let word = match enc {
            Encoding::Sop2 => sop2(name, dst, src[0], src[1]),
            Encoding::Sop1 => sop1(name, dst, src[0]),
            _ => sopc(name, src[0], src[1]),
        };
        let mut words = vec![word];
        words.extend(lit);
        self.a.w(&words);
        self.note(name);
    }

    fn sopk(&mut self, name: &'static str) {
        if name.starts_with("s_cbranch") || name.starts_with("s_setreg") || name.starts_with("s_getreg") || name.contains("waitcnt") || name.contains("subvector") || name.contains("call") || name.contains("version") {
            return;
        }
        let dst = self.s();
        let imm = self.rng.u32() as u16 & if self.rng.chance(0.7) { 0xff } else { 0xffff };
        self.a.w(&[sopk(name, dst, imm)]);
        self.note(name);
    }

    fn valu(&mut self, enc: Encoding, name: &'static str, float: bool) {
        let Some(sh) = vop3_shape(name) else { return };
        if sh.src.iter().any(|&d| d > 2) || sh.dst > 2 {
            return;
        }
        if name == "v_swap_b32" {
            let (a, mut b) = (self.v(), self.v());
            // `v_swap_b32 vN, vN` (a no-op) is valid code; FUZZ_SELF_SWAP=0
            // leaves it out, for runs that look past a known finding on it.
            while a == b && std::env::var("FUZZ_SELF_SWAP").is_ok_and(|v| v == "0") {
                b = self.v();
            }
            self.a.w(&[vop1(name, a, vgpr(b))]);
            self.note(name);
            return;
        }
        let vop3_only = enc == Encoding::Vop3;
        let short_ok = !vop3_only && !sh.carry && !sh.dst_sgpr;
        let use_vop3 = !short_ok || self.rng.chance(self.w.vop3_rate);
        let mut lit = None;
        if use_vop3 {
            // gfx10 VOP3 allows one literal.
            let mut src = [0u16; 3];
            for (i, &d) in sh.src.iter().enumerate() {
                src[i] = self.valu_src(d, float, true, &mut lit);
            }
            let mut m = Mods::default();
            let (fsrc, fdst) = float_types(name);
            if fsrc {
                for i in 0..float_srcs(name, sh.src.len()) {
                    if self.rng.chance(self.w.neg_rate / 2.0) {
                        m.neg |= 1 << i;
                    }
                    if self.rng.chance(self.w.abs_rate / 2.0) {
                        m.abs |= 1 << i;
                    }
                }
            }
            // larp lowers clamp and omod on 32-bit float results only.
            if fdst && name.ends_with("_f32") {
                m.clamp = self.rng.chance(self.w.clamp_rate);
                if self.rng.chance(self.w.omod_rate) && name.contains("_f32") {
                    m.omod = 1 + self.rng.below(3) as u8;
                }
            }
            if name.contains("_f16") {
                if self.rng.chance(0.2) {
                    m.opsel = self.rng.below(16) as u8;
                }
            }
            let (dst, sdst) = if sh.dst_sgpr {
                let d = if name.starts_with("v_cmp") { self.m() } else if sh.dst > 1 { self.s_aligned(2) } else { self.s() };
                (d, None)
            } else if sh.carry {
                let d = if sh.dst > 1 { self.v_aligned(2) } else { self.v() };
                (d, Some(self.m()))
            } else {
                (if sh.dst > 1 { self.v_aligned(2) } else { self.v() }, None)
            };
            let mut words = vop3(name, dst, sdst, src, m).to_vec();
            words.extend(lit);
            self.a.w(&words);
        } else {
            let s0 = self.valu_src(sh.src.first().copied().unwrap_or(1), float, true, &mut lit);
            let s1d = sh.src.get(1).copied().unwrap_or(1);
            let vs1 = if s1d > 1 { self.v_aligned(2) } else { self.v() };
            let dst = if sh.dst > 1 { self.v_aligned(2) } else { self.v() };
            // DPP / SDWA forms of 32-bit VOP1/VOP2 ops with a VGPR src0.
            let plain32 = sh.src.iter().all(|&d| d == 1) && sh.dst <= 1 && enc != Encoding::Vopc && !(name.contains("16") || name.contains("_f64"));
            let dpp_ok = matches!(self.stage, HwStage::Cs | HwStage::Ps);
            let (s0, extra) = if plain32 && dpp_ok && self.w.wave_rate > 0.0 && self.rng.chance(self.w.dpp_rate) {
                let src_v = self.v() as u8;
                if self.stage == HwStage::Ps {
                    let ctrl = *self.rng.pick(&[0x1Bu16, 0xE4, 0x4E, 0xB1]);
                    (0xFA, Some(dpp16(src_v, ctrl, 0xF, 0xF, false)))
                } else if self.rng.chance(0.5) {
                    let sel: [u8; 8] = std::array::from_fn(|_| self.rng.below(8) as u8);
                    (0xE9, Some(dpp8(src_v, sel)))
                } else {
                    let ctrl = *self.rng.pick(&[0x1Bu16, 0xE4, 0x4E, 0xB1, 0x140, 0x141, 0x111, 0x118, 0x101, 0x121, 0x150, 0x161]);
                    (0xFA, Some(dpp16(src_v, ctrl, 0xF, 0xF, self.rng.chance(0.5))))
                }
            } else if plain32 && self.rng.chance(self.w.sdwa_rate) {
                let src_v = self.v() as u8;
                (0xF9, Some(sdwa(src_v, 6, 2, self.rng.below(7) as u8, 6)))
            } else {
                (s0, lit)
            };
            let word = match enc {
                Encoding::Vop2 => vop2(name, dst, s0, vgpr(vs1) & 0xFF),
                Encoding::Vop1 => vop1(name, dst, s0),
                _ => vopc(name, s0, vgpr(vs1) & 0xFF),
            };
            let mut words = vec![word];
            words.extend(extra);
            self.a.w(&words);
        }
        self.note(name);
    }

    fn vop3p(&mut self, name: &'static str) {
        let Some(sh) = vop3_shape(name).or(Some(asm::Shape { dst: 1, dst_sgpr: false, src: vec![1, 1, 1], carry: false })) else {
            return;
        };
        let mut lit = None;
        let mut src = [0u16; 3];
        let n = if name.starts_with("v_fma") || name.starts_with("v_mad") || name.contains("dot") { 3 } else { 2 };
        let fp = name.contains("_f16") || name.contains("_f32");
        for s in src.iter_mut().take(n) {
            *s = self.valu_src(1, true, false, &mut lit);
        }
        let _ = sh;
        let words = vop3p(
            name,
            self.v(),
            src,
            self.rng.below(8) as u8,
            if self.rng.chance(0.8) { 7 } else { self.rng.below(8) as u8 },
            if fp && self.rng.chance(0.1) { self.rng.below(8) as u8 } else { 0 },
            if fp && self.rng.chance(0.1) { self.rng.below(8) as u8 } else { 0 },
            fp && self.rng.chance(0.05),
        );
        self.a.w(&words);
        self.note(name);
    }

    // ---- memory ------------------------------------------------------------

    fn mem(&mut self) {
        let name = *self.rng.weighted(&self.w.mem);
        let sh = |n: &str, d: u32| n.ends_with(&format!("x{d}")) || n.ends_with(&format!("xyz{}", "w".repeat(d.saturating_sub(3) as usize)));
        let dwords = |n: &str| -> u16 {
            if n.contains("x16") {
                16
            } else if n.contains("x8") {
                8
            } else if n.contains("x4") || n.ends_with("xyzw") {
                4
            } else if n.contains("x3") || n.ends_with("xyz") {
                3
            } else if n.contains("x2") || n.ends_with("_xy") {
                2
            } else {
                1
            }
        };
        let _ = sh;
        let off = |g: &mut Self| -> u16 { if g.rng.chance(0.5) { 4 * g.rng.below(16) as u16 * 16 } else { 0 } };
        if name.starts_with("s_buffer_load") {
            let d = dwords(name);
            // x8 and x16 take an aligned half or the whole 16-SGPR pool.
            let dst = self.s_aligned(d.max(1).next_power_of_two().min(16));
            let offset = 4 * self.rng.below(64) as u32;
            self.a.w(&smem(name, dst, S_CBV, offset, NULL, false));
        } else if name.starts_with("buffer_load") || name.starts_with("tbuffer_load") {
            if name.contains("lds") || name.contains("d16_hi") {
                return;
            }
            let d = dwords(name);
            let dst = if d > 1 { self.v_aligned(4) } else { self.v() };
            let typed = name.starts_with("tbuffer") || name.contains("format");
            let structured = !typed && self.rng.chance(0.3);
            let a = if structured {
                BufferAddr { idxen: true, offset: 4 * self.rng.below(4) as u16, ..Default::default() }
            } else {
                let tb = name.starts_with("tbuffer");
                BufferAddr { offen: !typed || tb, idxen: typed && !tb, offset: if typed { 0 } else { off(self) }, glc: self.rng.chance(0.05), ..Default::default() }
            };
            let (vaddr, rsrc) = if typed {
                (if name.starts_with("tbuffer") { V_ADDR } else { V_TID }, S_SRVT)
            } else if structured {
                (V_TID, S_SRVS)
            } else {
                (V_ADDR, S_SRV0)
            };
            let w = if name.starts_with("tbuffer") {
                let fmt = *self.rng.pick(&[20u8, 22, 22, 22, 32, 34, 63, 74, 77]);
                mtbuf(name, dst as u8, vaddr as u8, rsrc, int(0), fmt, a)
            } else {
                mubuf(name, dst as u8, vaddr as u8, rsrc, int(0), a)
            };
            self.a.w(&w);
        } else if name.starts_with("buffer_store") || name.starts_with("tbuffer_store") {
            if name.contains("d16_hi") {
                return;
            }
            let d = dwords(name);
            let src = if d > 1 { self.v_aligned(4) } else { self.v() };
            let typed = name.starts_with("tbuffer") || name.contains("format");
            let w = if typed {
                let a = BufferAddr { idxen: true, ..Default::default() };
                if name.starts_with("tbuffer") {
                    let fmt = match d {
                        1 => 22,
                        2 => 50,
                        _ => 77,
                    };
                    mtbuf(name, src as u8, V_TID as u8, S_UAVT, int(0), fmt, a)
                } else {
                    mubuf(name, src as u8, V_TID as u8, S_UAVT, int(0), a)
                }
            } else {
                let a = BufferAddr { offen: true, ..Default::default() };
                mubuf(name, src as u8, V_SLOT as u8, S_UAV1, int(0), a)
            };
            self.a.w(&w);
            if self.rng.chance(0.3) {
                self.a.w(&[sopk("s_waitcnt_vscnt", NULL, 0)]);
                self.note("s_waitcnt_vscnt");
            }
        } else if name.starts_with("buffer_atomic") {
            if name.contains("fcmpswap") || name.contains("fmin") || name.contains("fmax") || name.contains("csub") {
                return;
            }
            let wide = name.ends_with("x2");
            let cmp = name.contains("cmpswap");
            let n = if wide { 2 } else { 1 } * if cmp { 2 } else { 1 };
            let data = if n > 1 { self.v_aligned(4) } else { self.v() };
            // Each lane's own slot (past the stores' slots); a returned value
            // goes to the sink, as atomics' order across lanes is free.
            let glc = self.rng.chance(0.5);
            let data = if glc {
                let sink = self.sink();
                self.a.w(&[vop1("v_mov_b32", sink, vgpr(data))]);
                if n > 1 {
                    self.a.w(&[vop1("v_mov_b32", sink + 1, vgpr(data + 1))]);
                }
                sink
            } else {
                data
            };
            let a = BufferAddr { offen: true, glc, offset: 0, ..Default::default() };
            self.a.w(&mubuf(name, data as u8, V_GADDR as u8, S_UAV1, int(0), a));
        } else if name.starts_with("image_") {
            return self.image(name);
        } else if name.starts_with("ds_") {
            return self.lds(name);
        } else if name.starts_with("global_") {
            if name.contains("atomic") || name.contains("d16") || name.contains("lds") {
                return;
            }
            let d = dwords(name);
            if name.starts_with("global_load") {
                let dst = if d > 1 { self.v_aligned(4) } else { self.v() };
                self.a.w(&global(name, dst as u8, V_GADDR as u8, 0, S_ROOT_UAV, 0));
            } else {
                let src = if d > 1 { self.v_aligned(4) } else { self.v() };
                self.a.w(&global(name, 0, V_SLOT as u8, src as u8, S_ROOT_UAV, 0));
            }
        } else {
            return;
        }
        self.note(name);
        self.a.w(&[sopp("s_waitcnt", 0)]);
    }

    fn image(&mut self, name: &'static str) {
        if name.contains("bvh") || name.contains("msaa") || name.contains("_cd") || name.contains("_d") && name.contains("sample") && !name.contains("_d16") {
            return;
        }
        let store = name.starts_with("image_store");
        let atomic = name.starts_with("image_atomic");
        let load = name.starts_with("image_load") || store || atomic;
        let sampled = name.contains("sample") || name.contains("gather");
        // Implicit derivatives only where quads exist: pixel programs, or a
        // compute program at the profile's (low) rate.
        let implicit = sampled && !(name.contains("_l") || name.contains("_lz") || name.contains("_b") && false);
        if implicit && (self.stage == HwStage::Cs && !self.rng.chance(0.2) || self.stage == HwStage::Vs || self.depth > 0) {
            return;
        }
        if !(load || sampled || name == "image_get_resinfo") {
            return;
        }
        // One dimension per descriptor: the SRV image's is the program's
        // own, the UAV image is 2D.
        let dim = if store || atomic { 1 } else { self.image_dim };
        if load && dim == 3 {
            return;
        }
        // Gathers exist for 2D, cube and 2D-array images only, and
        // comparison sampling not for 3D (as in D3D).
        if name.contains("gather") && !matches!(dim, 1 | 3 | 5) || name.contains("_c") && sampled && dim == 2 {
            return;
        }
        let coords: u16 = match dim {
            0 => 1,
            1 | 4 => 2,
            2 | 3 | 5 => 3,
            _ => 2,
        };
        let offset = u16::from(name.ends_with("_o"));
        let lod = u16::from(name.contains("_l") && !name.contains("_lz") || name.contains("_mip") || name.contains("_b"));
        let cmp = u16::from(name.contains("_c"));
        let regs = offset + cmp + coords + lod;
        let addr = self.v_aligned(8);
        for i in 0..regs {
            if sampled && implicit && self.stage == HwStage::Ps && i >= offset + cmp {
                self.a.w(&[vop1("v_mov_b32", addr + i, vgpr(V_COORD + (i - offset - cmp).min(2)))]);
            } else if sampled && i >= offset + cmp {
                self.a.w(&[vop1("v_cvt_f32_u32", addr + i, vgpr(V_TID))]);
                self.a.w(&vop3("v_mul_f32", addr + i, None, [vgpr(addr + i), LITERAL, 0], Mods::default()));
                self.a.w(&[0x3c80_0000]);
            } else if (store || atomic) && i == offset + cmp {
                self.a.w(&[vop2("v_and_b32", addr + i, int(63), V_TID)]);
            } else if (store || atomic) && i == offset + cmp + 1 {
                self.a.w(&[vop2("v_lshrrev_b32", addr + i, int(6), V_TID)]);
            } else if store || atomic {
                self.a.w(&[vop1("v_mov_b32", addr + i, int(0))]);
            } else {
                self.a.w(&[vop2("v_and_b32", addr + i, int(7), V_TID)]);
            }
        }
        let dmask = if name == "image_get_resinfo" || store {
            0xF
        } else if name.contains("gather") || cmp == 1 || atomic {
            if atomic && name.contains("cmpswap") { 3 } else { 1 << self.rng.below(if atomic { 1 } else { 4 }) }
        } else {
            *self.rng.pick(&[1u8, 3, 7, 0xF, 1, 0xF])
        };
        let glc = atomic && self.rng.chance(0.5);
        let data = if glc { self.sink() } else { self.v_aligned(4) };
        let args = ImageArgs { dmask, dim, glc, ..Default::default() };
        let rsrc = if store || atomic { S_UIMG } else { S_IMG };
        self.a.w(&mimg(name, data as u8, addr as u8, rsrc, S_SAMP, args));
        self.a.w(&[sopp("s_waitcnt", 0)]);
        self.note(name);
    }

    fn lds(&mut self, name: &'static str) {
        if self.lds_bytes == 0 {
            return;
        }
        let ok = matches!(
            name,
            "ds_write_b32" | "ds_read_b32" | "ds_write_b64" | "ds_read_b64" | "ds_write2_b32" | "ds_read2_b32" | "ds_add_u32" | "ds_add_rtn_u32" | "ds_max_u32" | "ds_min_u32" | "ds_or_b32" | "ds_and_b32" | "ds_xor_b32" | "ds_swizzle_b32" | "ds_bpermute_b32" | "ds_permute_b32" | "ds_read_u8" | "ds_read_u16" | "ds_write_b8" | "ds_write_b16" | "ds_add_f32" | "ds_max_rtn_u32" | "ds_write_b128" | "ds_read_b128" | "ds_write2st64_b32" | "ds_read2st64_b32" | "ds_wrxchg_rtn_b32" | "ds_max_i32" | "ds_min_i32" | "ds_cmpst_rtn_b32" | "ds_inc_u32" | "ds_dec_u32" | "ds_sub_u32" | "ds_max_rtn_i32" | "ds_add_rtn_f32" | "ds_or_rtn_b32" | "ds_and_rtn_b32" | "ds_read_i8" | "ds_read_i16" | "ds_read_u8_d16" | "ds_read_u16_d16" | "ds_write_b16_d16_hi" | "ds_read_u16_d16_hi" | "ds_write_b96" | "ds_read_b96"
        );
        if !ok {
            return;
        }
        let d = self.v();
        let data = if name.contains("b64") { self.v_aligned(2) } else if name.contains("b128") || name.contains("b96") { self.v_aligned(4) } else { self.v() };
        if name == "ds_swizzle_b32" {
            let pat: u16 = *self.rng.pick(&[0x041F, 0x081F, 0x101F, 0x201F, 0x401F, 0x8000 | 0x1B]);
            self.a.w(&ds(name, d as u8, data as u8, 0, 0, pat as u8, (pat >> 8) as u8));
        } else if name.contains("permute") {
            // Byte address of another lane: (tid ^ k) * 4.
            let t = self.v();
            let w_ = [vop2("v_xor_b32", t, int(1 + self.rng.below(15) as i32), V_TID)];
            self.a.w(&w_);
            self.a.w(&[vop2("v_lshlrev_b32", t, int(2), t)]);
            self.a.w(&ds(name, d as u8, t as u8, data as u8, 0, 0, 0));
        } else {
            // LDS memory: only where every lane runs, each lane writing its
            // own 16-byte slot, then a barrier, reads anywhere, a barrier.
            if self.depth > 0 || name.contains("st64") && !name.contains("read") {
                return;
            }
            let read = name.contains("read");
            let rtn = name.contains("rtn") || name.contains("wrxchg");
            if read {
                let (o0, o1) = if name.contains("read2st64") {
                    (self.rng.below(4) as u8, 4 + self.rng.below(4) as u8)
                } else if name.contains("read2") {
                    (self.rng.below(16) as u8, 16 + self.rng.below(16) as u8)
                } else {
                    (4 * self.rng.below(32) as u8, 0)
                };
                self.a.w(&[sopp("s_waitcnt", 0), sopp("s_barrier", 0)]);
                self.a.w(&ds(name, d as u8, V_ADDR as u8, 0, 0, o0, o1));
                self.a.w(&[sopp("s_waitcnt", 0), sopp("s_barrier", 0)]);
            } else {
                let size = if name.contains("b128") { 16 } else if name.contains("b96") { 12 } else if name.contains("b64") { 8 } else { 4 };
                let (o0, o1) = if name.contains("write2") { (0u8, 1 + self.rng.below(3) as u8) } else { (if size <= 8 { 4 * self.rng.below((16 - size) / 4 + 1) as u8 } else { 0 }, 0) };
                let dst = if rtn { self.sink() } else { d };
                let cmp = name.contains("cmpst");
                let data1 = if cmp { self.v() } else { data };
                self.a.w(&ds(name, dst as u8, V_SLOT as u8, data as u8, data1 as u8, o0, o1));
            }
        }
        self.a.w(&[sopp("s_waitcnt", 0)]);
        self.note(name);
    }

    // ---- wave ops ------------------------------------------------------------

    fn wave_op(&mut self) {
        if self.stage != HwStage::Cs {
            // Outside compute only quad operations are translatable.
            if self.stage != HwStage::Ps {
                return;
            }
            let (d, v) = (self.v(), self.v() as u8);
            if self.rng.chance(0.5) {
                let ctrl = *self.rng.pick(&[0x1Bu16, 0xE4, 0x4E, 0xB1, 0x55, 0xAA, 0x00, 0xFF]);
                self.a.w(&[vop1("v_mov_b32", d, 0xFA), dpp16(v, ctrl, 0xF, 0xF, false)]);
                self.note("v_mov_b32");
            } else {
                let sel = self.rng.below(256) as u16;
                let pat = 0x8000 | sel;
                self.a.w(&ds("ds_swizzle_b32", d as u8, v, 0, 0, pat as u8, (pat >> 8) as u8));
                self.a.w(&[sopp("s_waitcnt", 0)]);
                self.note("ds_swizzle_b32");
            }
            return;
        }
        match self.rng.below(9) {
            0 => {
                let s = self.s();
                let v = self.v();
                self.a.w(&[vop1("v_readfirstlane_b32", s, vgpr(v))]);
                self.note("v_readfirstlane_b32");
            }
            1 => {
                let s = self.s();
                let v = self.v();
                let lane = int(self.rng.below(if self.wave64 { 64 } else { 32 }) as i32);
                self.a.w(&vop3("v_readlane_b32", s, None, [vgpr(v), lane.min(int(64)), 0], Mods::default()));
                self.note("v_readlane_b32");
            }
            2 => {
                let s = self.s();
                let v = self.v();
                let lane = int(self.rng.below(32) as i32);
                self.a.w(&vop3("v_writelane_b32", v, None, [sgpr(s), lane, 0], Mods::default()));
                self.note("v_writelane_b32");
            }
            3 if self.depth == 0 && self.stage == HwStage::Cs => {
                // Ballot: compare to an SGPR mask, count it.
                let m = self.m();
                let v = self.v();
                let v2 = self.v();
                let w_ = vop3("v_cmp_lt_u32", m, None, [vgpr(v), vgpr(v2), 0], Mods::default());
                self.a.w(&w_);
                let n = self.s();
                let w_ = [sop1(self.b("s_bcnt1_i32_b32", "s_bcnt1_i32_b64"), n, sgpr(m))];
                self.a.w(&w_);
                let f = self.s();
                let w_ = [sop1(self.b("s_ff1_i32_b32", "s_ff1_i32_b64"), f, sgpr(m))];
                self.a.w(&w_);
                // Use the mask as a lane select.
                let d = self.v();
                let w_ = vop3("v_cndmask_b32", d, None, [vgpr(self.v()), vgpr(self.v()), sgpr(m)], Mods::default());
                self.a.w(&w_);
                self.note("v_cmp_lt_u32");
                self.note("v_cndmask_b32");
            }
            4 => {
                let d = self.v();
                self.a.w(&vop3("v_mbcnt_lo_u32_b32", d, None, [int(-1), int(0), 0], Mods::default()));
                if self.wave64 {
                    self.a.w(&vop3("v_mbcnt_hi_u32_b32", d, None, [int(-1), vgpr(d), 0], Mods::default()));
                }
                self.note("v_mbcnt_lo_u32_b32");
            }
            5 => {
                let d = self.v();
                let n = *self.rng.pick(&["v_permlane16_b32", "v_permlanex16_b32"]);
                let (s1, s2) = (self.s(), self.s());
                let w_ = vop3(n, d, None, [vgpr(self.v()), sgpr(s1), sgpr(s2)], Mods::default());
                self.a.w(&w_);
                self.note(n);
            }
            6 => {
                // VCC as a carry: 64-bit add.
                let (d, x, y) = (self.v_aligned(2), self.v_aligned(2), self.v_aligned(2));
                let carry = if self.wave64 { VCC_LO } else { VCC_LO };
                self.a.w(&vop3("v_add_co_u32", d, Some(carry), [vgpr(x), vgpr(y), 0], Mods::default()));
                self.a.w(&[vop2("v_add_co_ci_u32", d + 1, vgpr(x + 1), (vgpr(y + 1) & 0xFF) as u16)]);
                self.note("v_add_co_u32");
                self.note("v_add_co_ci_u32");
            }
            7 if self.rng.chance(0.004) => {
                // A double-precision reduction over lanes: DPP8 moves of both
                // halves, then v_add_f64, as the console compiler writes them.
                let x = self.v_aligned(2);
                let t = self.v_aligned(2);
                if t != x {
                    for sel in [[1u8, 0, 3, 2, 5, 4, 7, 6], [2, 2, 0, 0, 6, 6, 4, 4], [4, 4, 4, 4, 0, 0, 0, 0]] {
                        self.a.w(&[vop1("v_mov_b32", t, 0xE9), dpp8(x as u8, sel)]);
                        self.a.w(&[vop1("v_mov_b32", t + 1, 0xE9), dpp8(x as u8 + 1, sel)]);
                        self.a.w(&vop3("v_add_f64", x, None, [vgpr(t), vgpr(x), 0], Mods::default()));
                    }
                    self.note("v_add_f64");
                }
            }
            7 => {
                let d = self.v();
                let w_ = [vopc("v_cmp_gt_f32", vgpr(self.v()), (vgpr(self.v()) & 0xFF) as u16)];
                self.a.w(&w_);
                let w_ = [vop2("v_cndmask_b32", d, vgpr(self.v()), (vgpr(self.v()) & 0xFF) as u16)];
                self.a.w(&w_);
                self.note("v_cndmask_b32");
            }
            _ => {
                let d = self.v();
                let w_ = [vop2("v_fmamk_f32", d, vgpr(self.v()), (vgpr(self.v()) & 0xFF) as u16), 0x3f00_0000];
                self.a.w(&w_);
                self.note("v_fmamk_f32");
            }
        }
    }

    // ---- control flow ----------------------------------------------------------

    fn save(&mut self) -> Option<u16> {
        let n = u16::from(self.mask_dw());
        if self.save_top + n > S_SAVE_END {
            return None;
        }
        let s = self.save_top;
        self.save_top += 2;
        Some(s)
    }

    fn unsave(&mut self) {
        self.save_top -= 2;
    }

    /// A per-lane condition into VCC.
    fn lane_cond(&mut self) {
        let name = *self.rng.pick(&["v_cmp_lt_u32", "v_cmp_gt_f32", "v_cmp_eq_u32", "v_cmp_ne_u32", "v_cmp_lt_i32", "v_cmp_ge_f32", "v_cmp_lg_f32", "v_cmp_u_f32"]);
        let s0 = if self.rng.chance(0.3) { vgpr(V_TID) } else { vgpr(self.v()) };
        let s1 = self.v();
        self.a.w(&[vopc(name, s0, (vgpr(s1) & 0xFF) as u16)]);
        self.note(name);
    }

    fn region(&mut self) {
        while self.budget > 0 {
            self.budget -= 1;
            let r = (self.rng.next() >> 11) as f64 / (1u64 << 53) as f64;
            let cf = self.cf_rate / (1.0 + 0.5 * f64::from(self.depth));
            if r < cf && self.depth < 4 {
                self.depth += 1;
                if self.rng.chance(self.loop_share) && self.loop_depth < 3 {
                    match self.rng.below(5) {
                        0 | 1 => self.divergent_loop(),
                        2 => self.uniform_loop(),
                        _ if self.w.wave_rate > 0.0 && matches!(self.stage, HwStage::Cs | HwStage::Ps) => self.waterfall(),
                        _ => self.uniform_loop(),
                    }
                } else {
                    match self.rng.below(12) {
                        0..=4 => self.divergent_if(),
                        5 => self.divergent_if_else(),
                        6..=8 => self.uniform_if(),
                        9 => self.wqm_region(),
                        _ => self.cmpx_region(),
                    }
                }
                self.depth -= 1;
            } else if r < cf + self.w.wave_rate {
                self.wave_op();
            } else if r < cf + self.w.wave_rate + self.w.select_rate {
                self.select();
            } else if r < cf + self.w.wave_rate + self.w.select_rate + self.w.carry_rate {
                self.carry_chain();
            } else if r < cf + 0.03 + self.w.nop_rate {
                self.a.w(&[sopp("s_nop", self.rng.below(4) as u16)]);
                self.note("s_nop");
            } else if r < cf + 0.035 + self.w.nop_rate {
                match self.rng.below(3) {
                    0 => self.const_table_read(),
                    1 => self.scalar64(),
                    _ => {
                        self.a.w(&[vop1("v_nop", 0, 0)]);
                        self.note("v_nop");
                    }
                }
            } else if r < cf + 0.035 + self.w.nop_rate + self.w.mem_rate {
                self.mem();
            } else {
                self.alu();
            }
            if self.depth > 0 && self.rng.chance(1.0 / (8.0 + 30.0 / (1.0 + f64::from(self.depth)))) {
                return;
            }
        }
    }

    /// A descriptor picked per lane, made uniform by a waterfall loop: each
    /// round takes the first lane's index, runs the lanes that agree with
    /// it, and drops them from the loop mask (`s_andn2_wrexec`). Or the same
    /// loop around an indexed VGPR read (`v_movrels` / `v_movreld` with M0).
    fn waterfall(&mut self) {
        let Some(keep) = self.save() else { return };
        let Some(left) = self.save() else {
            self.unsave();
            return;
        };
        let idx = self.v();
        // A per-lane index 0..3 (`movrel`) or byte offset of one of 4 descriptors.
        let movrel = self.rng.chance(0.25);
        self.a.w(&[vop2("v_and_b32", idx, int(3), V_TID)]);
        if !movrel {
            self.a.w(&[vop2("v_lshlrev_b32", idx, int(5), idx)]);
            self.a.w(&[vop2("v_add_nc_u32", idx, LITERAL, idx), SRV_PICKED_BYTES]);
        }
        let x = self.b("s_mov_b32", "s_mov_b64");
        self.a.w(&[sop1(x, keep, sgpr(EXEC_LO)), sop1(x, left, sgpr(EXEC_LO))]);
        let top = self.a.label();
        self.a.place(top);
        self.a.w(&[vop1("v_readfirstlane_b32", S_PICK, vgpr(idx))]);
        let cmpx = vop3("v_cmpx_eq_u32", EXEC_LO, None, [sgpr(S_PICK), vgpr(idx), 0], Mods::default());
        self.a.w(&cmpx);
        if movrel {
            let d = self.v();
            self.a.w(&[sop1("s_mov_b32", M0, sgpr(S_PICK))]);
            let n = if self.rng.chance(0.5) { "v_movrels_b32" } else { "v_movreld_b32" };
            let src = V_POOL + self.rng.below(u64::from(self.vpool - 4)) as u16;
            self.a.w(&[vop1(n, if n == "v_movreld_b32" { src } else { d }, vgpr(if n == "v_movreld_b32" { d } else { src }))]);
            if self.stage == HwStage::Ps {
                self.a.w(&[sop1("s_mov_b32", M0, sgpr(S_PRIM_MASK))]);
            }
            self.note(n);
        } else {
            let dst = self.v_aligned(4);
            const DESC: u16 = S_PICKED;
            self.a.w(&smem("s_load_dwordx4", DESC, S_TPTR + 2, 0, S_PICK, false));
            self.a.w(&[sopp("s_waitcnt", 0)]);
            self.a.w(&mubuf("buffer_load_dwordx4", dst as u8, V_ADDR as u8, DESC, int(0), BufferAddr { offen: true, ..Default::default() }));
            self.note("buffer_load_dwordx4");
        }
        let wr = self.b("s_andn2_wrexec_b32", "s_andn2_wrexec_b64");
        self.a.w(&[sop1(wr, left, sgpr(left))]);
        self.note(wr);
        self.a.branch("s_cbranch_execnz", top);
        self.a.w(&[sop1(x, EXEC_LO, sgpr(keep)), sopp("s_waitcnt", 0)]);
        self.note("v_cmpx_eq_u32");
        self.unsave();
        self.unsave();
    }

    /// A per-lane select on a compare, through VCC or an SGPR mask.
    fn select(&mut self) {
        let d = self.v();
        let (a, b) = (self.v(), self.v());
        if self.rng.chance(0.7) {
            self.lane_cond();
            let mut lit = None;
            let s0 = self.valu_src(1, false, true, &mut lit);
            let mut words = vec![vop2("v_cndmask_b32", d, s0, b)];
            words.extend(lit);
            self.a.w(&words);
        } else {
            let m = self.m();
            let name = *self.rng.pick(&["v_cmp_gt_f32", "v_cmp_lt_u32", "v_cmp_eq_u32", "v_cmp_nlt_f32", "v_cmp_ne_u32"]);
            let (x, y) = (self.v(), self.v());
            self.a.w(&vop3(name, m, None, [vgpr(x), vgpr(y), 0], Mods::default()));
            self.a.w(&vop3("v_cndmask_b32", d, None, [vgpr(a), vgpr(b), sgpr(m)], Mods::default()));
            self.note(name);
        }
        self.note("v_cndmask_b32");
    }

    /// A 64-bit add or subtract through a VCC carry.
    fn carry_chain(&mut self) {
        let (d, x, y) = (self.v_aligned(2), self.v_aligned(2), self.v_aligned(2));
        let (lo, hi) = *self.rng.pick(&[("v_add_co_u32", "v_add_co_ci_u32"), ("v_sub_co_u32", "v_sub_co_ci_u32"), ("v_subrev_co_u32", "v_subrev_co_ci_u32")]);
        self.a.w(&vop3(lo, d, Some(VCC_LO), [vgpr(x), vgpr(y), 0], Mods::default()));
        self.a.w(&[vop2(hi, d + 1, vgpr(x + 1), y + 1)]);
        self.note(lo);
        self.note(hi);
    }

    /// Whole quads on: `s_wqm` of EXEC around a region.
    fn wqm_region(&mut self) {
        let Some(sv) = self.save() else { return };
        let x = self.b("s_mov_b32", "s_mov_b64");
        let wqm = self.b("s_wqm_b32", "s_wqm_b64");
        self.a.w(&[sop1(x, sv, sgpr(EXEC_LO)), sop1(wqm, EXEC_LO, sgpr(EXEC_LO))]);
        self.note(wqm);
        self.region();
        self.a.w(&[sop1(x, EXEC_LO, sgpr(sv))]);
        self.unsave();
    }

    /// A read of the constant table the compiler appends after the code,
    /// addressed through `s_getpc_b64`.
    fn const_table_read(&mut self) {
        let table = *self.const_table.get_or_insert_with(|| self.a.label());
        let p = self.s_aligned(2);
        let anchor = self.a.label();
        self.a.w(&[sop1("s_getpc_b64", p, 0)]);
        self.a.place(anchor);
        self.a.w(&[sop2("s_add_u32", p, sgpr(p), LITERAL)]);
        self.a.distance(table, anchor);
        // the literal counts from the s_add: `s_getpc` gives its own end
        self.a.w(&[sop2("s_addc_u32", p + 1, sgpr(p + 1), int(0))]);
        let d = self.s_aligned(4);
        let n = *self.rng.pick(&["s_load_dwordx4", "s_load_dwordx2", "s_load_dword"]);
        self.a.w(&smem(n, d, p, 4 * self.rng.below(4) as u32, NULL, false));
        self.a.w(&[sopp("s_waitcnt", 0)]);
        self.note("s_getpc_b64");
        self.note("s_addc_u32");
        self.note(n);
    }

    /// 64-bit scalar arithmetic through SCC carries.
    fn scalar64(&mut self) {
        let (d, x, y) = (self.s_aligned(2), self.s_aligned(2), self.s_aligned(2));
        let (lo, hi) = if self.rng.chance(0.5) { ("s_add_u32", "s_addc_u32") } else { ("s_sub_u32", "s_subb_u32") };
        self.a.w(&[sop2(lo, d, sgpr(x), sgpr(y)), sop2(hi, d + 1, sgpr(x + 1), sgpr(y + 1))]);
        if self.rng.chance(0.3) {
            let c = self.s();
            self.a.w(&[sop2("s_cselect_b32", c, sgpr(x), sgpr(y))]);
            self.note("s_cselect_b32");
        }
        self.note(lo);
        self.note(hi);
    }

    fn divergent_if(&mut self) {
        let Some(sv) = self.save() else { return };
        self.lane_cond();
        let end = self.a.label();
        let w_ = [sop1(self.b("s_and_saveexec_b32", "s_and_saveexec_b64"), sv, sgpr(VCC_LO))];
        self.a.w(&w_);
        self.a.branch("s_cbranch_execz", end);
        self.region();
        self.a.place(end);
        let w_ = [sop2(self.b("s_or_b32", "s_or_b64"), EXEC_LO, sgpr(EXEC_LO), sgpr(sv))];
        self.a.w(&w_);
        self.note("s_cbranch_execz");
        self.unsave();
    }

    fn divergent_if_else(&mut self) {
        let Some(sv) = self.save() else { return };
        self.lane_cond();
        let (els, end) = (self.a.label(), self.a.label());
        let w_ = [sop1(self.b("s_and_saveexec_b32", "s_and_saveexec_b64"), sv, sgpr(VCC_LO))];
        self.a.w(&w_);
        let w_ = [sop2(self.b("s_xor_b32", "s_xor_b64"), sv, sgpr(EXEC_LO), sgpr(sv))];
        self.a.w(&w_);
        self.a.branch("s_cbranch_execz", els);
        self.region();
        self.a.place(els);
        let w_ = [sop1(self.b("s_or_saveexec_b32", "s_or_saveexec_b64"), sv, sgpr(sv))];
        self.a.w(&w_);
        let w_ = [sop2(self.b("s_xor_b32", "s_xor_b64"), EXEC_LO, sgpr(EXEC_LO), sgpr(sv))];
        self.a.w(&w_);
        self.a.branch("s_cbranch_execz", end);
        self.region();
        self.a.place(end);
        let w_ = [sop2(self.b("s_or_b32", "s_or_b64"), EXEC_LO, sgpr(EXEC_LO), sgpr(sv))];
        self.a.w(&w_);
        self.unsave();
    }

    fn uniform_if(&mut self) {
        let end = self.a.label();
        if self.rng.chance(0.5) {
            let name = *self.rng.pick(&["s_cmp_eq_u32", "s_cmp_lg_u32", "s_cmp_lt_i32", "s_cmp_gt_u32"]);
            let w_ = [sopc(name, sgpr(if self.rng.chance(0.5) { S_CONST + self.rng.below(4) as u16 } else { self.s() }), int(self.rng.below(8) as i32))];
            self.a.w(&w_);
            let br = *self.rng.pick(&["s_cbranch_scc0", "s_cbranch_scc1"]);
            self.a.branch(br, end);
            self.note(br);
        } else {
            // A uniform condition through VCC, as the compiler makes it.
            let m = self.m();
            let w_ = [sopc("s_cmp_eq_u32", sgpr(S_CONST + self.rng.below(4) as u16), int(0))];
            self.a.w(&w_);
            let w_ = [sop2(self.b("s_cselect_b32", "s_cselect_b64"), m, sgpr(EXEC_LO), int(0))];
            self.a.w(&w_);
            let w_ = [sop2(self.b("s_and_b32", "s_and_b64"), VCC_LO, sgpr(EXEC_LO), sgpr(m))];
            self.a.w(&w_);
            let br = *self.rng.pick(&["s_cbranch_vccz", "s_cbranch_vccnz"]);
            self.a.branch(br, end);
            self.note(br);
        }
        self.region();
        if self.rng.chance(0.3) {
            let after = self.a.label();
            self.a.branch("s_branch", after);
            self.a.place(end);
            self.region();
            self.a.place(after);
        } else {
            self.a.place(end);
        }
    }

    fn uniform_loop(&mut self) {
        let c = S_LOOP + self.loop_depth as u16;
        let trips = 1 + self.rng.below(6) as i32;
        self.a.w(&[sop1("s_mov_b32", c, int(trips))]);
        let top = self.a.label();
        self.a.place(top);
        self.loop_depth += 1;
        self.region();
        self.loop_depth -= 1;
        self.a.w(&[sop2("s_add_i32", c, sgpr(c), int(-1))]);
        self.a.w(&[sopc("s_cmp_lg_u32", sgpr(c), int(0))]);
        self.a.branch("s_cbranch_scc1", top);
        self.note("s_cbranch_scc1");
    }

    fn divergent_loop(&mut self) {
        let Some(brk) = self.save() else { return };
        // A per-lane trip count in a VGPR the body never writes.
        let c = 2 + (self.loop_vgpr_top % 4);
        self.loop_vgpr_top += 1;
        self.a.w(&[vop2("v_and_b32", c, int(7), (vgpr(V_TID) & 0xFF) as u16)]);
        self.a.w(&[vop2("v_add_nc_u32", c, int(1), c)]);
        let w_ = [sop1(self.b("s_mov_b32", "s_mov_b64"), brk, int(0))];
        self.a.w(&w_);
        let top = self.a.label();
        self.a.place(top);
        self.loop_depth += 1;
        self.region();
        self.loop_depth -= 1;
        self.a.w(&[vop2("v_add_nc_u32", c, int(-1), c)]);
        self.a.w(&[vopc("v_cmp_eq_u32", int(0), c)]);
        let w_ = [sop2(self.b("s_or_b32", "s_or_b64"), brk, sgpr(VCC_LO), sgpr(brk))];
        self.a.w(&w_);
        let w_ = [sop2(self.b("s_andn2_b32", "s_andn2_b64"), EXEC_LO, sgpr(EXEC_LO), sgpr(brk))];
        self.a.w(&w_);
        self.a.branch("s_cbranch_execnz", top);
        let w_ = [sop2(self.b("s_or_b32", "s_or_b64"), EXEC_LO, sgpr(EXEC_LO), sgpr(brk))];
        self.a.w(&w_);
        self.note("s_cbranch_execnz");
        self.unsave();
    }

    /// EXEC narrowed by `v_cmpx_*`, then restored.
    fn cmpx_region(&mut self) {
        let Some(sv) = self.save() else { return };
        let w_ = [sop1(self.b("s_mov_b32", "s_mov_b64"), sv, sgpr(EXEC_LO))];
        self.a.w(&w_);
        let name = *self.rng.weighted(&self.w.cmpx);
        let wide = name.ends_with("64");
        let (x, y) = if wide { (self.v_aligned(2), self.v_aligned(2)) } else { (self.v(), self.v()) };
        if vopc_short_ok(name) && self.rng.chance(0.7) {
            self.a.w(&[vopc(name, vgpr(x), y)]);
        } else {
            let w_ = vop3(name, EXEC_LO, None, [vgpr(x), vgpr(y), 0], Mods::default());
            self.a.w(&w_);
        }
        self.note(name);
        let end = self.a.label();
        self.a.branch("s_cbranch_execz", end);
        self.region();
        self.a.place(end);
        let w_ = [sop1(self.b("s_mov_b32", "s_mov_b64"), EXEC_LO, sgpr(sv))];
        self.a.w(&w_);
        self.unsave();
    }
}

fn vopc_short_ok(name: &str) -> bool {
    opcode(Encoding::Vopc, name).is_some()
}

/// One compute program and what running it needs.
pub struct Generated {
    pub program: NativeProgram,
    pub meta: Meta,
    pub emitted: BTreeMap<&'static str, u64>,
}

/// A random compute program following `w`.
/// A size bucket of the profile, at most `cap` and at most `Weights::max_size`
/// when set (small programs for reducing a finding).
fn size_bucket(w: &Weights, rng: &mut Rng, cap: u64) -> u64 {
    let cap = w.max_size.map_or(cap, |m| m.clamp(16, cap));
    if w.sizes.is_empty() { 256.min(cap) } else { (*rng.weighted(&w.sizes)).clamp(16, cap) }
}

pub fn compute(w: &Weights, seed: u64) -> Generated {
    let mut rng = Rng(seed);
    let wave64 = rng.chance(w.wave64_rate);
    let threads = if w.threads.is_empty() { [64, 1, 1] } else { *rng.weighted(&w.threads) };
    let threads = if threads.iter().product::<u32>() > 256 { [64, 1, 1] } else { threads };
    let lds_bytes = if rng.chance(0.4) { 8192 } else { 0 };
    // A size bucket of the profile, then a size within it.
    let bucket = size_bucket(w, &mut rng, 8192);
    let target = (bucket + rng.below(bucket)) as i64;
    // Loops and branches for that size, as the profile has them.
    let loops = if w.loops.is_empty() { 2 } else { *rng.weighted(&w.loops) };
    let loops = (loops + rng.below(loops.max(1))) as f64;
    let branches = w.branch_rate * target as f64;
    let cf_rate = ((branches.max(loops * 2.0)) / target as f64).clamp(0.002, 0.15);
    let loop_share = (loops / (branches.max(1.0))).clamp(0.05, 0.8);
    let mut g = Gen {
        rng,
        w,
        a: Asm::default(),
        wave64,
        stage: HwStage::Cs,
        vpool: 24,
        lds_bytes,
        save_top: S_SAVE,
        loop_vgpr_top: 0,
        depth: 0,
        loop_depth: 0,
        budget: target,
        cf_rate,
        loop_share,
        const_table: None,
        interp_inputs: 0,
        image_dim: 1,
        emitted: BTreeMap::new(),
        meta: Meta::default(),
    };
    let flat = threads.iter().product::<u32>();
    g.image_dim = pick_dim(&mut g);
    prologue_cs(&mut g);
    g.region();
    epilogue_cs(&mut g);
    if let Some(t) = g.const_table {
        g.a.place(t);
        let words: Vec<u32> = (0..16).map(|_| g.rng.u32()).collect();
        g.a.w(&words);
    }
    let code = g.a.finish();
    let user = u32::from(USER_SGPRS);
    let (layout, used) = resources();
    // rsrc2: user SGPRs, TGID_X_EN, LDS size (in 512-byte units).
    let rsrc2 = user << 1 | 1 << 7 | (g.lds_bytes / 512) << 15;
    let vgprs = V_POOL + g.vpool + 8;
    g.meta.set("stage", "cs");
    g.meta.set("wave64", wave64);
    g.meta.set("threads", format!("{}x{}x{}", threads[0], threads[1], threads[2]));
    g.meta.set("flat_threads", flat);
    g.meta.set("buffer_bytes", 65536);
    g.meta.set("dispatch", "1x1x1");
    g.meta.set("compare", "uav0 uav1 uav_typed uav_image root_uav");
    g.meta.set("structured_stride", 16);
    g.meta.set("image", "64x64x8");
    g.meta.set("lds_bytes", g.lds_bytes);
    view_meta(&mut g);
    g.meta.set("seed", seed);
    let program = NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs,
        layout,
        used,
        io: StageIo::Cs(ComputeIo { rsrc2, threads }),
        code,
    };
    Generated { program, meta: g.meta, emitted: g.emitted }
}

fn pick_dim(g: &mut Gen) -> u8 {
    let d = if g.w.image_dims.is_empty() { g.rng.below(6) as u8 } else { *g.rng.weighted(&g.w.image_dims) };
    if d > 5 { 1 } else { d }
}

/// What each descriptor of [`resources`] must be, for the world that runs
/// the program: `table:byte offset:kind[:shape:format]`.
fn view_meta(g: &mut Gen) {
    let image = match g.image_dim {
        0 => "image1d:64",
        1 => "image2d:64x64",
        2 => "image3d:64x64x8",
        3 => "imagecube:64x64",
        4 => "image1darray:64x8",
        _ => "image2darray:64x64x8",
    };
    let views = [
        "uav:0:raw".to_string(),
        "uav:32:raw".into(),
        "uav:64:typed:R32_FLOAT".into(),
        "uav:96:image2d:64x64:R32G32B32A32_FLOAT".into(),
        "srv:0:raw".into(),
        "srv:32:cbv".into(),
        format!("srv:64:{image}:R32G32B32A32_FLOAT"),
        "srv:96:typed:R32G32B32A32_FLOAT".into(),
        "srv:128:structured:16".into(),
        "srv:160:raw".into(),
        "srv:192:raw".into(),
        "srv:224:raw".into(),
        "srv:256:raw".into(),
    ];
    g.meta.set("views", views.join(" "));
}

/// The root layout and used descriptors every generated program shares.
fn resources() -> (Vec<RootParam>, Vec<UsedResource>) {
    let table = |off: u32, register: u32, slot: u8, ud: u16| RootParam {
        root: RootType::Table,
        table_offset_dwords: off,
        sgprs: 1,
        base_register: register,
        user_data: ud as u8,
        slot,
    };
    let layout = vec![
        table(0, 0, 0, S_UAV_TABLE),
        table(0, 0, 1, S_SRV_TABLE),
        RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: S_CONST as u8, slot: 2 },
        RootParam { root: RootType::Descriptor, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: S_ROOT_UAV as u8, slot: 3 },
    ];
    let used_at = |kind, ud: u16, slot: u8, off: u32, register: u32, stride: u32, dwords: u8| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: off,
        lower_bound: register,
        stride,
        dwords,
        user_data: ud as u8,
        slot,
    };
    let (u, t) = (S_UAV_TABLE, S_SRV_TABLE);
    let mut used = vec![
        used_at(ResourceType::Uav, u, 0, 0, 0, 1, 4),
        used_at(ResourceType::Uav, u, 0, 8, 1, 1, 4),
        used_at(ResourceType::Uav, u, 0, 16, 2, 0, 4),
        used_at(ResourceType::Uav, u, 0, 24, 3, 0, 8),
        used_at(ResourceType::Srv, t, 1, 0, 0, 1, 4),
        used_at(ResourceType::Cbv, t, 1, 8, 0, 0, 4),
        used_at(ResourceType::Srv, t, 1, 16, 1, 0, 8),
        used_at(ResourceType::Srv, t, 1, 24, 2, 0, 4),
        used_at(ResourceType::Srv, t, 1, 32, 3, 16, 4),
    ];
    for k in 0..4 {
        used.push(used_at(ResourceType::Srv, t, 1, SRV_PICKED_BYTES / 4 + 8 * k, 4 + k, 1, 4));
    }
    used.push(UsedResource { kind: ResourceType::Uav, root: RootType::Descriptor, table_offset_dwords: 0, lower_bound: 0, stride: 1, dwords: 0, user_data: S_ROOT_UAV as u8, slot: 3 });
    (layout, used)
}

fn prologue_cs(g: &mut Gen) {
    // The compiler's usual head: prefetch padding and the scratch registers.
    if g.rng.chance(0.8) {
        g.a.w(&[vop1("v_nop", 0, 0), sopp("s_nop", 0), vop1("v_nop", 0, 0), sopp("s_inst_prefetch", 3)]);
        g.note("v_nop");
        g.note("s_inst_prefetch");
    }
    if g.rng.chance(0.3) {
        // hwreg(HW_REG_SHADER_FLAT_SCRATCH_LO/HI) = 0
        g.a.w(&[sopk("s_setreg_imm32_b32", 0, 20 | 31 << 11), 0, sopk("s_setreg_imm32_b32", 0, 21 | 31 << 11), 0]);
        g.note("s_setreg_imm32_b32");
    }
    prologue_common(g);
}

/// Descriptors, addresses and every pool register, for any stage (`V_TID`
/// already holds the invocation's unique id).
fn prologue_common(g: &mut Gen) {
    // Table pointers: low half from the user SGPR, high half 0.
    g.a.w(&[sop1("s_mov_b32", S_TPTR, sgpr(S_UAV_TABLE)), sop1("s_mov_b32", S_TPTR + 1, int(0))]);
    g.a.w(&[sop1("s_mov_b32", S_TPTR + 2, sgpr(S_SRV_TABLE)), sop1("s_mov_b32", S_TPTR + 3, int(0))]);
    for (dst, base, off, n) in [
        (S_UAV0, S_TPTR, 0, "s_load_dwordx4"),
        (S_UAV1, S_TPTR, 32, "s_load_dwordx4"),
        (S_UAVT, S_TPTR, 64, "s_load_dwordx4"),
        (S_UIMG, S_TPTR, 96, "s_load_dwordx8"),
        (S_SRV0, S_TPTR + 2, 0, "s_load_dwordx4"),
        (S_CBV, S_TPTR + 2, 32, "s_load_dwordx4"),
        (S_IMG, S_TPTR + 2, 64, "s_load_dwordx8"),
        (S_SRVT, S_TPTR + 2, 96, "s_load_dwordx4"),
        (S_SRVS, S_TPTR + 2, 128, "s_load_dwordx4"),
    ] {
        g.a.w(&smem(n, dst, base, off, NULL, false));
    }
    // An immediate sampler: point, clamp to edge.
    for (i, v) in [0x0000_0049u32, 0, 0, 0].iter().enumerate() {
        g.a.w(&[sop1("s_mov_b32", S_SAMP + i as u16, LITERAL), *v]);
    }
    g.a.w(&[vop2("v_lshlrev_b32", V_ADDR, int(2), V_TID), vop2("v_lshlrev_b32", V_SLOT, int(4), V_TID)]);
    g.a.w(&[vop2("v_add_nc_u32", V_GADDR, LITERAL, V_ADDR), 8192]);
    g.a.w(&[sopp("s_waitcnt", 0)]);
    for i in 0..g.vpool {
        let v = V_POOL + i;
        match i % 4 {
            0 => g.a.w(&mubuf("buffer_load_dword", v as u8, V_ADDR as u8, S_SRV0, int(0), BufferAddr { offen: true, offset: 256 * (i / 4), ..Default::default() })),
            1 => g.a.w(&[vop1("v_cvt_f32_u32", v, vgpr(V_TID))]),
            2 => g.a.w(&vop3("v_mad_u32_u24", v, None, [vgpr(V_TID), int(7), sgpr(S_CONST + (i % 4))], Mods::default())),
            _ if g.interp_inputs > 0 && g.rng.chance(0.7) => {
                let attr = g.rng.below(u64::from(g.interp_inputs)) as u8;
                let chan = g.rng.below(4) as u8;
                // Inputs 2 and up are flat (constant across the primitive).
                if attr >= 2 {
                    g.a.w(&[vintrp("v_interp_mov_f32", v as u8, 2, attr, chan)]);
                    g.note("v_interp_mov_f32");
                } else {
                    g.a.w(&[vintrp("v_interp_p1_f32", v as u8, V_I_COPY as u8, attr, chan), vintrp("v_interp_p2_f32", v as u8, V_J_COPY as u8, attr, chan)]);
                    g.note("v_interp_p1_f32");
                    g.note("v_interp_p2_f32");
                }
            }
            _ => {
                let (c, lit) = g.literal_or_const(true);
                let mut words = vec![vop1("v_mov_b32", v, c)];
                words.extend(lit);
                g.a.w(&words);
            }
        }
    }
    for i in 0..4 {
        g.a.w(&[vop1("v_mov_b32", 2 + i, int(i as i32))]);
    }
    g.a.w(&smem("s_buffer_load_dwordx16", S_POOL.start, S_CBV, 0, NULL, false));
    g.a.w(&[sopp("s_waitcnt", 0)]);
    for i in 0..4 {
        g.a.w(&[sop2("s_xor_b32", S_POOL.start + i, sgpr(S_POOL.start + i), sgpr(S_CONST + i))]);
    }
    if g.stage == HwStage::Cs {
        g.a.w(&[sop2("s_add_u32", S_POOL.start + 4, sgpr(S_POOL.start + 4), sgpr(S_TGID))]);
    }
    // Lane masks from the start: VCC and the mask pool.
    g.a.w(&[vopc("v_cmp_lt_u32", vgpr(V_TID), V_POOL + 2)]);
    let mut m = S_MASK.start;
    while m < S_MASK.end {
        g.a.w(&vop3("v_cmp_gt_u32", m, None, [vgpr(V_POOL + 2 + (m - S_MASK.start)), vgpr(V_TID), 0], Mods::default()));
        m += 2;
    }
    if g.lds_bytes > 0 {
        g.a.w(&ds("ds_write_b32", 0, V_ADDR as u8, V_POOL as u8 + 1, 0, 0, 0));
        g.a.w(&[sopp("s_waitcnt", 0), sopp("s_barrier", 0)]);
    }
}

fn epilogue_cs(g: &mut Gen) {
    g.a.w(&[sopp("s_waitcnt", 0)]);
    if g.lds_bytes > 0 {
        g.a.w(&[sopp("s_barrier", 0)]);
    }
    store_all(g);
    g.a.w(&[sopp("s_endpgm", 0)]);
}

/// Every pool VGPR, then every pool SGPR, to UAV 0: value k of invocation t
/// (its `V_TID`, below 4096) at (k * 4096 + t) * 4.
fn store_all(g: &mut Gen) {
    let at = 2u16;
    let t = 3u16;
    let n = g.vpool + (S_POOL.end - S_POOL.start);
    for k in 0..n {
        g.a.w(&[vop2("v_add_nc_u32", at, LITERAL, V_ADDR), 16384 * u32::from(k)]);
        let v = if k < g.vpool {
            V_POOL + k
        } else {
            g.a.w(&[vop1("v_mov_b32", t, sgpr(S_POOL.start + k - g.vpool))]);
            t
        };
        g.a.w(&mubuf("buffer_store_dword", v as u8, at as u8, S_UAV0, int(0), BufferAddr { offen: true, ..Default::default() }));
    }
    g.meta.set("uav0_bytes", 16384 * u32::from(n));
    g.meta.set("uav0_layout", "value k of invocation t at (k*4096 + t)*4; k < 24 VGPRs then 16 SGPRs");
}



/// A random pixel or vertex program following `w`.
pub fn graphics(w: &Weights, stage: HwStage, seed: u64) -> Generated {
    use larp_shader::native::{PsInput, Usage, VsInput, VsOutput};
    let mut rng = Rng(seed);
    let wave64 = rng.chance(w.wave64_rate);
    let bucket = size_bucket(w, &mut rng, 8192);
    let target = (bucket + rng.below(bucket)) as i64;
    let loops = if w.loops.is_empty() { 1 } else { *rng.weighted(&w.loops) };
    let loops = (loops + rng.below(loops.max(1))) as f64;
    let branches = w.branch_rate * target as f64;
    let cf_rate = ((branches.max(loops * 2.0)) / target as f64).clamp(0.002, 0.15);
    let loop_share = (loops / (branches.max(1.0))).clamp(0.05, 0.8);
    let inputs = if stage == HwStage::Ps { 1 + rng.below(4) as u8 } else { 0 };
    let mut g = Gen {
        rng,
        w,
        a: Asm::default(),
        wave64,
        stage,
        vpool: 24,
        lds_bytes: 0,
        save_top: S_SAVE,
        loop_vgpr_top: 0,
        depth: 0,
        loop_depth: 0,
        budget: target,
        cf_rate,
        loop_share,
        const_table: None,
        interp_inputs: inputs,
        image_dim: 1,
        emitted: BTreeMap::new(),
        meta: Meta::default(),
    };
    g.image_dim = pick_dim(&mut g);
    let x = g.b("s_mov_b32", "s_mov_b64");
    if g.rng.chance(0.8) {
        g.a.w(&[vop1("v_nop", 0, 0), sopp("s_nop", 0), vop1("v_nop", 0, 0), sopp("s_inst_prefetch", 3)]);
    }
    let io;
    if stage == HwStage::Ps {
        // v0, v1: i, j (perspective, center); v2, v3: the pixel's x, y.
        let wqm = g.b("s_wqm_b32", "s_wqm_b64");
        g.a.w(&[sop1(x, S_WQM_SAVE, sgpr(EXEC_LO)), sop1(wqm, EXEC_LO, sgpr(EXEC_LO))]);
        g.note(wqm);
        g.a.w(&[sop1("s_mov_b32", M0, sgpr(S_PRIM_MASK))]);
        g.a.w(&[vop1("v_mov_b32", V_I_COPY, vgpr(0)), vop1("v_mov_b32", V_J_COPY, vgpr(1))]);
        for c in 0..3u16 {
            g.a.w(&[vintrp("v_interp_p1_f32", (V_COORD + c) as u8, V_I_COPY as u8, 0, c as u8), vintrp("v_interp_p2_f32", (V_COORD + c) as u8, V_J_COPY as u8, 0, c as u8)]);
        }
        // The pixel's own id: x + 64 * y.
        g.a.w(&[vop1("v_cvt_u32_f32", 4, vgpr(2)), vop1("v_cvt_u32_f32", 5, vgpr(3))]);
        g.a.w(&vop3("v_lshl_add_u32", V_TID, None, [vgpr(5), int(6), vgpr(4)], Mods::default()));
        prologue_common(&mut g);
        let and = g.b("s_and_b32", "s_and_b64");
        g.a.w(&[sop2(and, EXEC_LO, sgpr(EXEC_LO), sgpr(S_WQM_SAVE))]);
        g.region();
        // Every pool value to UAV 0 by pixel, and the VGPRs out through six
        // render targets.
        g.a.w(&[sopp("s_waitcnt", 0)]);
        store_all(&mut g);
        for mrt in 0..6u16 {
            let r = (V_POOL + 4 * mrt) as u8;
            g.a.w(&exp(mrt as u8, 0xF, [r, r + 1, r + 2, r + 3], mrt == 5, mrt == 5, false));
        }
        g.note("exp");
        io = StageIo::Ps {
            inputs: (0..inputs)
                .map(|k| PsInput { usage: Usage::Generic, row: k, mask: 0xF, attr: k, flat: k >= 2, fp16: false, pack2: false, row2: 0 })
                .collect(),
            input_addr: 1 << 1 | 1 << 8 | 1 << 9,
            db_shader_control: 0,
            patches: Vec::new(),
        };
        g.meta.set("stage", "ps");
        g.meta.set("render_targets", "6 x 64x64 R32G32B32A32 (raw bits)");
        g.meta.set("viewport", "64x64, one triangle pair covering it");
    } else {
        // v0: the vertex id; attributes in v[40..47] (rows 0, 1).
        g.a.w(&[vop1("v_mov_b32", V_TID, vgpr(0))]);
        prologue_common(&mut g);
        for k in 0..8u16 {
            g.a.w(&[vop2("v_xor_b32", V_POOL + k, vgpr(40 + k), V_POOL + k)]);
        }
        g.region();
        g.a.w(&[sopp("s_waitcnt", 0)]);
        store_all(&mut g);
        for p in 0..5u16 {
            let r = (V_POOL + 4 + 4 * p) as u8;
            g.a.w(&exp(32 + p as u8, 0xF, [r, r + 1, r + 2, r + 3], false, false, false));
        }
        let r = V_POOL as u8;
        g.a.w(&vop3("v_cvt_f32_u32", (V_POOL + 3) as u16, None, [vgpr(V_TID), 0, 0], Mods::default()));
        g.a.w(&exp(12, 0xF, [r, r + 1, r + 2, r + 3], true, false, false));
        g.note("exp");
        io = StageIo::Vs {
            inputs: vec![VsInput { usage: Usage::Generic, row: 0, mask: 0xF, vgpr: 40 }, VsInput { usage: Usage::Generic, row: 1, mask: 0xF, vgpr: 44 }],
            outputs: (0..5).map(|p| VsOutput { usage: Usage::Generic, row: 2 + p, param: p, fp16: false, pack2: false }).collect(),
        };
        g.meta.set("stage", "vs");
        g.meta.set("outputs", "pos0 + param0..4, raw bits");
    }
    g.a.w(&[sopp("s_endpgm", 0)]);
    if let Some(t) = g.const_table {
        g.a.place(t);
        let words: Vec<u32> = (0..16).map(|_| g.rng.u32()).collect();
        g.a.w(&words);
    }
    let code = g.a.finish();
    let (layout, used) = resources();
    g.meta.set("wave64", wave64);
    g.meta.set("buffer_bytes", 65536);
    g.meta.set("structured_stride", 16);
    g.meta.set("image", "64x64x8");
    view_meta(&mut g);
    g.meta.set("seed", seed);
    g.meta.set("compare", "outputs only (UAV stores from many invocations may race)");
    let program = NativeProgram { stage, wave64, vgprs: 48, layout, used, io, code };
    Generated { program, meta: g.meta, emitted: g.emitted }
}


/// A random mesh program following `w`: one wave64 group whose lanes each
/// make one vertex and one triangle, after the body; the vertex and
/// primitive counts announced with `s_sendmsg` (GS_ALLOC_REQ), exports
/// guarded by lane < count, as the console's compiler lays them out.
pub fn mesh(w: &Weights, seed: u64) -> Generated {
    use larp_shader::native::{MeshIo, Usage, VsOutput};
    let mut rng = Rng(seed);
    let bucket = size_bucket(w, &mut rng, 4096);
    let target = (bucket + rng.below(bucket)) as i64;
    let loops = if w.loops.is_empty() { 1 } else { *rng.weighted(&w.loops) } as f64;
    let branches = w.branch_rate * target as f64;
    let cf_rate = ((branches.max(loops * 2.0)) / target as f64).clamp(0.002, 0.15);
    let loop_share = (loops / (branches.max(1.0))).clamp(0.05, 0.8);
    let verts = 3 + rng.below(62) as u32;
    let prims = 1 + rng.below(u64::from(verts)) as u32;
    let mut g = Gen {
        rng,
        w,
        a: Asm::default(),
        wave64: true,
        stage: HwStage::Ms,
        vpool: 24,
        lds_bytes: 0,
        save_top: S_SAVE,
        loop_vgpr_top: 0,
        depth: 0,
        loop_depth: 0,
        budget: target,
        cf_rate,
        loop_share,
        const_table: None,
        interp_inputs: 0,
        image_dim: 1,
        emitted: BTreeMap::new(),
        meta: Meta::default(),
    };
    g.image_dim = pick_dim(&mut g);
    if g.rng.chance(0.8) {
        g.a.w(&[vop1("v_nop", 0, 0), sopp("s_nop", 0), vop1("v_nop", 0, 0), sopp("s_inst_prefetch", 3)]);
    }
    // Mesh user data arrives after 8 system SGPRs: move it where the rest
    // of the generator expects it (the compiler's own copies look alike).
    for i in 0..USER_SGPRS {
        g.a.w(&[sop1("s_mov_b32", i, sgpr(8 + i))]);
    }
    g.a.w(&[sop1("s_mov_b64", EXEC_LO, int(-1))]);
    // The lane: v0 = mbcnt.
    g.a.w(&vop3("v_mbcnt_lo_u32_b32", V_TID, None, [int(-1), int(0), 0], Mods::default()));
    g.a.w(&vop3("v_mbcnt_hi_u32_b32", V_TID, None, [int(-1), vgpr(V_TID), 0], Mods::default()));
    g.note("v_mbcnt_lo_u32_b32");
    g.note("v_mbcnt_hi_u32_b32");
    prologue_common(&mut g);
    g.region();
    g.a.w(&[sopp("s_waitcnt", 0)]);
    store_all(&mut g);
    // GS_ALLOC_REQ: m0 = vertices | primitives << 12.
    g.a.w(&[sop1("s_mov_b32", M0, LITERAL), verts | prims << 12]);
    g.a.w(&[sopp("s_sendmsg", 9), sopp("s_waitcnt", 0)]);
    g.note("s_sendmsg");
    let sv = S_SAVE;
    // Primitives: lane p < prims exports triangle (p, p+1, p+2) mod verts.
    g.a.w(&[vopc("v_cmp_gt_u32", LITERAL, V_TID), prims]);
    g.a.w(&[sop1("s_and_saveexec_b64", sv, sgpr(VCC_LO))]);
    let skip = g.a.label();
    g.a.branch("s_cbranch_execz", skip);
    let (i1, i2, pv) = (2u16, 3u16, 4u16);
    g.a.w(&[vop2("v_add_nc_u32", i1, int(1), V_TID), vop2("v_add_nc_u32", i2, int(2), V_TID)]);
    for r in [i1, i2] {
        g.a.w(&[vopc("v_cmp_le_u32", LITERAL, r), verts]);
        g.a.w(&[vop2("v_subrev_nc_u32", 5, LITERAL, r), verts]);
        g.a.w(&[vop2("v_cndmask_b32", r, vgpr(r), 5)]);
    }
    g.a.w(&vop3("v_lshl_or_b32", pv, None, [vgpr(i1), int(10), vgpr(V_TID)], Mods::default()));
    g.a.w(&vop3("v_lshl_or_b32", pv, None, [vgpr(i2), int(20), vgpr(pv)], Mods::default()));
    g.a.w(&exp(20, 0x1, [pv as u8, 0, 0, 0], true, false, false));
    g.a.place(skip);
    g.a.w(&[sop1("s_mov_b64", EXEC_LO, sgpr(sv))]);
    // Vertices: lane v < verts exports its position and 4 parameters.
    g.a.w(&[vopc("v_cmp_gt_u32", LITERAL, V_TID), verts]);
    g.a.w(&[sop1("s_and_saveexec_b64", sv, sgpr(VCC_LO))]);
    let end = g.a.label();
    g.a.branch("s_cbranch_execz", end);
    let r = V_POOL as u8;
    g.a.w(&exp(12, 0xF, [r, r + 1, r + 2, r + 3], true, false, false));
    for p in 0..4u8 {
        let r = (V_POOL + 4 + 4 * u16::from(p)) as u8;
        g.a.w(&exp(32 + p, 0xF, [r, r + 1, r + 2, r + 3], false, false, false));
    }
    g.note("exp");
    g.a.place(end);
    g.a.w(&[sopp("s_endpgm", 0)]);
    if let Some(t) = g.const_table {
        g.a.place(t);
        let words: Vec<u32> = (0..16).map(|_| g.rng.u32()).collect();
        g.a.w(&words);
    }
    let code = g.a.finish();
    let (layout, used) = resources();
    let io = StageIo::Ms(MeshIo {
        outputs: (0..4).map(|p| VsOutput { usage: Usage::Generic, row: 1 + p, param: p, fp16: false, pack2: false }).collect(),
        clip_cntl: 0,
        threads: 64,
        max_vertices: verts,
        max_primitives: prims,
        topology: 2,
        lds_bytes: 0,
    });
    view_meta(&mut g);
    g.meta.set("stage", "ms");
    g.meta.set("wave64", true);
    g.meta.set("dispatch", "1x1x1");
    g.meta.set("vertices", verts);
    g.meta.set("primitives", prims);
    g.meta.set("buffer_bytes", 65536);
    g.meta.set("structured_stride", 16);
    g.meta.set("seed", seed);
    g.meta.set("compare", "uav0 + mesh outputs (pos0, param0..3, triangles)");
    let program = NativeProgram { stage: HwStage::Ms, wave64: true, vgprs: 48, layout, used, io, code };
    Generated { program, meta: g.meta, emitted: g.emitted }
}

/// One calibration step: generates `n` programs with `w` (seeds from
/// `first`), compares each opcode's share of instructions with the target
/// profile's, and scales the filler weights (ALU, memory), the select rate
/// and the branch rate by target share / suite share (clamped to 1/4..4).
/// The idioms the generator adds around the filler (prologue, address math,
/// region bookkeeping, the per-invocation stores) dilute the filler's mix,
/// so a few steps bring the whole program's opcode mix closer to the
/// target's. Counts only; returns the summed absolute share error (in
/// percent of instructions) over the target's opcodes, measured before the
/// step.
pub fn calibrate(w: &mut Weights, target: &Profile, st: &str, n: u64, first: u64, make: &dyn Fn(&Weights, u64) -> Generated) -> f64 {
    if target.under(&format!("op/{st}")).next().is_none() {
        return 0.0;
    }
    let mut suite = Profile::default();
    for seed in first..first + n {
        crate::profile::measure_program(&make(w, seed).program, &mut suite);
    }
    let key = |p: &Profile| p.get(&format!("insts/{st}")).max(1) as f64;
    let (tn, sn) = (key(target), key(&suite));
    let prefix = format!("op/{st}");
    let share = |p: &Profile, total: f64, name: &str| p.get(&format!("{prefix}/{name}")) as f64 / total;
    let ratio = |name: &str| {
        let s = share(&suite, sn, name);
        if s == 0.0 { 1.0 } else { (share(target, tn, name) / s).clamp(0.25, 4.0) }
    };
    for list in [&mut w.alu, &mut w.mem] {
        for (name, wt) in list.iter_mut() {
            *wt = ((*wt as f64) * ratio(name)).round().max(1.0) as u64;
        }
    }
    w.select_rate = (w.select_rate * ratio("v_cndmask_b32")).min(0.15);
    let branches = |p: &Profile, total: f64| p.under("cfg/branch").map(|x| x.1).sum::<u64>() as f64 / total;
    // The profile counts branches over every stage.
    let all = |p: &Profile| p.counts.iter().filter(|(k, _)| k.starts_with("insts/")).map(|x| *x.1).sum::<u64>().max(1) as f64;
    let (tb, sb) = (branches(target, all(target)), branches(&suite, sn));
    if sb > 0.0 && tb > 0.0 {
        w.branch_rate = (w.branch_rate * (tb / sb).clamp(0.25, 4.0)).clamp(0.005, 0.15);
    }
    target.under(&prefix).map(|(name, _)| (share(target, tn, name) - share(&suite, sn, name)).abs()).sum::<f64>() * 100.0
}
