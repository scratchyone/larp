//! One opcode in one form: the program, its translation, the runs, and the
//! comparison with rdna2-sem's concrete reading.

use larp_shader::emit::harness::{self, Buffer, Denorm, HostModel, Lanes, NanRule, ResKey, Rounding, Translated, ZeroOrder};
use larp_shader::gfx10::Encoding;
use rdna2_sem::bv::C;
use rdna2_sem::ops::{Def, LaneIn, Op, Ty};

use crate::enc::{self, Mods, VCC};
use crate::inputs::{self, Rng};
use crate::prog::{self, LANES, MARKER, RECORD_DWORDS};

/// The title's FLOAT_MODE (larp `emit/lower.rs`): f32 denormals flushed in and
/// out, f16/f64 kept, round to nearest even everywhere.
pub const TITLE_MODE: u32 = 0xC0;

thread_local! {
    static MODE: std::cell::Cell<u32> = const { std::cell::Cell::new(TITLE_MODE) };
}

/// The MODE the reference runs under (default [`TITLE_MODE`]; DX10_CLAMP is bit 8,
/// IEEE bit 9). larp models only FLOAT_MODE 0xC0, so other values ask what the title's
/// program resource bits are.
pub fn set_mode(m: u32) {
    MODE.with(|c| c.set(m));
}

pub fn mode() -> u32 {
    MODE.with(|c| c.get())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Form {
    /// A scalar ALU op (one case per run).
    pub salu: bool,
    /// The VOP3 encoding (else the short one).
    pub e64: bool,
    pub wave64: bool,
    pub mods: Mods,
    /// EXEC while the op runs (0: every lane). The result registers hold a
    /// marker value before, and EXEC is full again for the stores, so inactive
    /// lanes are compared too (they must keep it).
    pub exec: u64,
}

impl Form {
    pub fn label(&self) -> String {
        let m = self.mods;
        let mut s = format!("{} w{}", if self.salu { "salu" } else if self.e64 { "e64" } else { "e32" }, if self.wave64 { 64 } else { 32 });
        for (n, v) in [("abs", m.abs), ("neg", m.neg), ("omod", m.omod), ("opsel", m.opsel)] {
            if v != 0 {
                s += &format!(" {n}={v}");
            }
        }
        if m.clamp {
            s += " clamp";
        }
        if self.exec != 0 {
            s += &format!(" exec={:#x}", self.exec);
        }
        s
    }
}

/// The best guess at NVIDIA's D3D12 behaviour (unverified, see the report):
/// f32 denormals flushed under DXIL's "any", f16/f64 kept, the canonical NaN,
/// `FMad` fused, -0 below +0, f32→f16 toward zero.
pub const NV_GUESS: HostModel = HostModel {
    f32_denorm: Denorm::Flush,
    f16_denorm: Denorm::Preserve,
    f64_denorm: Denorm::Preserve,
    nan: NanRule::Canonical,
    fmad_fused: true,
    zero_order: ZeroOrder::Signed,
    f32_to_f16: Rounding::TowardZero,
    f32_tiny_before_rounding: false,
    fp_to_int_saturates: true,
    saturate_zero_positive: false,
};

/// Every model the host-defined search tries.
pub fn models() -> Vec<HostModel> {
    let mut v = Vec::new();
    for f32_denorm in [Denorm::Flush, Denorm::Preserve] {
        // DXIL: f16 and f64 denormals are always kept (DXC wiki, Denorm Mode).
        for f16_denorm in [Denorm::Preserve] {
            for nan in [NanRule::Canonical, NanRule::Propagate] {
                for fmad_fused in [true, false] {
                    for zero_order in [ZeroOrder::Signed, ZeroOrder::First, ZeroOrder::Second] {
                        for f32_to_f16 in [Rounding::TowardZero, Rounding::NearestEven] {
                            for f32_tiny_before_rounding in [false, true] {
                                for saturate_zero_positive in [false, true] {
                                    v.push(HostModel { f32_denorm, f16_denorm, f64_denorm: f16_denorm, nan, fmad_fused, zero_order, f32_to_f16, f32_tiny_before_rounding, fp_to_int_saturates: true, saturate_zero_positive });
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    v.sort_by_key(distance);
    v
}

/// How many knobs a model turns from [`NV_GUESS`].
fn distance(m: &HostModel) -> usize {
    let k = knobs(m);
    if k.is_empty() { 0 } else { k.split(", ").count() }
}

/// How a model differs from [`NV_GUESS`], in words.
pub fn knobs(m: &HostModel) -> String {
    let g = NV_GUESS;
    let mut v = Vec::new();
    if m.f32_denorm != g.f32_denorm {
        v.push("f32 denormals kept");
    }
    if m.f16_denorm != g.f16_denorm {
        v.push("f16/f64 denormals flushed");
    }
    if m.nan != g.nan {
        v.push("NaN propagated");
    }
    if m.fmad_fused != g.fmad_fused {
        v.push("FMad unfused");
    }
    if m.zero_order != g.zero_order {
        v.push(if m.zero_order == ZeroOrder::First { "min/max ±0: first" } else { "min/max ±0: second" });
    }
    if m.f32_to_f16 != g.f32_to_f16 {
        v.push("f32→f16 to nearest");
    }
    if m.saturate_zero_positive != g.saturate_zero_positive {
        v.push("Saturate(-0) = +0");
    }
    if m.f32_tiny_before_rounding != g.f32_tiny_before_rounding {
        v.push("f32 flush on tininess before rounding");
    }
    v.join(", ")
}

/// Classes of a case's outcome.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Class {
    Match,
    /// Equal under another host model (the knobs named).
    Host(String),
    /// Both NaN with different payloads under every model.
    NanPayload,
    /// An approximate DXIL operation decided the bits.
    Approx,
    /// No model gives rdna2-sem's bits: a semantics bug or a larp deviation, to triage.
    Unexplained,
}

#[derive(Debug, Clone)]
pub struct Example {
    pub src: Vec<u64>,
    pub want_d: Option<u64>,
    pub got_d: Option<u64>,
    pub want_sd: Option<u64>,
    pub got_sd: Option<u64>,
    pub class: Class,
}

#[derive(Debug, Default)]
pub struct Report {
    pub cases: u64,
    pub counts: std::collections::BTreeMap<Class, u64>,
    pub examples: Vec<Example>,
    pub dx_ops: Vec<u32>,
    pub undefined: Vec<String>,
    pub error: Option<String>,
    pub sp3: Vec<String>,
    pub approximate: bool,
    /// Matching cases that would differ if the host kept f32 denormals.
    pub needs_ftz: u64,
}

/// The body for `op` in `form`, or why there is none.
pub fn body(op: &Op, form: Form) -> Result<Vec<u32>, String> {
    let place = *enc::places().get(op.name).ok_or("not an ALU opcode the decoder names")?;
    let bit_src: Vec<bool> = op.src.iter().map(|t| *t == Ty::Bit).collect();
    let vsrc = |k: usize| if bit_src.get(k) == Some(&true) { VCC } else { prog::vsrc(k) };
    let n = op.src.len();
    let srcs = [vsrc(0), if n > 1 { vsrc(1) } else { 0 }, if n > 2 { vsrc(2) } else { 0 }];
    let srcs = srcs.map(|s| if s == 0 { enc::ic(0) } else { s });
    let has_d = op.dst.is_some();
    let m = form.mods;
    if form.salu {
        let ssrc = |k: usize| u16::from(prog::SSRC[k]);
        return match place.enc {
            Encoding::Sop1 if n == 1 || (n == 2 && bit_src[1]) => Ok(enc::sop1(place.op, prog::SDST, ssrc(0))),
            Encoding::Sop2 if n == 2 || (n == 3 && bit_src[2]) => Ok(enc::sop2(place.op, prog::SDST, ssrc(0), ssrc(1))),
            Encoding::Sopc if n == 2 && !has_d => Ok(enc::sopc(place.op, ssrc(0), ssrc(1))),
            _ => Err(format!("no scalar form generated for {:?} with {n} sources", place.enc)),
        };
    }
    if matches!(place.enc, Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopc | Encoding::Sopk) {
        return Err("a scalar op".into());
    }
    if form.e64 || matches!(place.enc, Encoding::Vop3 | Encoding::Vop3p) {
        if !form.e64 {
            return Err("only an e64 form".into());
        }
        if place.enc == Encoding::Vop3p {
            return Ok(enc::vop3p(place.op, prog::DST, srcs, m));
        }
        let e = enc::e64_op(place).ok_or("no e64 form")?;
        if op.name.contains("mac") && n == 3 && !bit_src[2] {
            // The accumulator is the destination (its src2 field names it).
            let mut w = mac_preload(op);
            w.extend(enc::vop3(e, prog::DST, None, [srcs[0], srcs[1], enc::v(prog::DST)], m));
            return Ok(w);
        }
        return Ok(match (place.enc, has_d, op.sd) {
            (Encoding::Vopc, _, _) => enc::vop3(e, VCC as u8, None, srcs, m),
            (_, true, true) => enc::vop3(e, prog::DST, Some(VCC as u8), srcs, m),
            _ => enc::vop3(e, prog::DST, None, srcs, m),
        });
    }
    if m != Mods::default() {
        return Err("modifiers need the e64 form".into());
    }
    match place.enc {
        Encoding::Vop1 if n == 1 => Ok(enc::vop1(place.op, prog::DST, srcs[0])),
        Encoding::Vopc if n == 2 => Ok(enc::vopc(place.op, srcs[0], prog::SRC[1])),
        Encoding::Vop2 if n == 2 || (n == 3 && bit_src[2]) => Ok(enc::vop2(place.op, prog::DST, srcs[0], prog::SRC[1])),
        Encoding::Vop2 if n == 3 && op.name.contains("mac") => {
            let mut w = mac_preload(op);
            w.extend(enc::vop2(place.op, prog::DST, srcs[0], prog::SRC[1]));
            Ok(w)
        }
        _ => Err(format!("no e32 form generated for {:?} with {n} sources", place.enc)),
    }
}

/// Moves the accumulator operand into the destination register (the mac forms).
fn mac_preload(op: &Op) -> Vec<u32> {
    let mov = enc::places()["v_mov_b32"].op;
    let mut w = enc::vop1(mov, prog::DST, prog::vsrc(2));
    if op.src[2].width() == 64 {
        w.extend(enc::vop1(mov, prog::DST + 1, prog::vsrc(2) + 1));
    }
    w
}

/// The forms of `op` to try: e32 where it has one, e64, each at wave32 and wave64.
pub fn forms(op: &Op) -> Vec<Form> {
    let mut v = Vec::new();
    for wave64 in [false, true] {
        let f = Form { salu: true, e64: false, wave64, mods: Mods::default(), exec: 0 };
        if body(op, f).is_ok() {
            v.push(f);
        }
        for e64 in [false, true] {
            let f = Form { salu: false, e64, wave64, mods: Mods { opsel_hi: 7, ..Mods::default() }, exec: 0 };
            let f = if enc::places().get(op.name).is_some_and(|p| p.enc == Encoding::Vop3p) { f } else { Form { mods: Mods::default(), ..f } };
            if body(op, f).is_ok() {
                v.push(f);
            }
        }
    }
    v
}

/// The modifier forms of `op` (e64, wave32), for the whole-program reference only:
/// abs/neg on every and on single sources, omod 1-3, clamp, clamp with omod; for VOP3P,
/// neg/neg_hi and op_sel/op_sel_hi variants.
pub fn mod_forms(op: &Op) -> Vec<Form> {
    let Some(place) = enc::places().get(op.name) else { return Vec::new() };
    let n = op.src.iter().filter(|t| **t != Ty::Bit).count() as u8;
    let all = (1u8 << n) - 1;
    let base = Form { salu: false, e64: true, wave64: false, mods: Mods::default(), exec: 0 };
    let mut v = Vec::new();
    if place.enc == Encoding::Vop3p {
        let d = Mods { opsel_hi: 7, ..Mods::default() };
        for m in [
            Mods { neg: all, ..d },
            Mods { neg_hi: all, ..d },
            Mods { neg: 1, neg_hi: 2 & all, ..d },
            Mods { opsel: all, ..d },
            Mods { opsel_hi: 0, ..d },
            Mods { opsel: 1, opsel_hi: 6 & 7, ..d },
            Mods { clamp: true, ..d },
        ] {
            v.push(Form { mods: m, ..base });
        }
    } else if op.float_mods && op.src.iter().any(|t| t.is_float()) {
        let mut ms = vec![
            Mods { abs: all, ..Mods::default() },
            Mods { neg: all, ..Mods::default() },
            Mods { neg: 1, ..Mods::default() },
            Mods { abs: 1, neg: 2 & all, ..Mods::default() },
        ];
        if op.dst.is_some_and(|t| t.is_float()) {
            ms.extend([1, 2, 3].map(|o| Mods { omod: o, ..Mods::default() }));
            ms.push(Mods { clamp: true, ..Mods::default() });
            ms.push(Mods { clamp: true, omod: 1, ..Mods::default() });
        }
        v.extend(ms.into_iter().map(|m| Form { mods: m, ..base }));
    }
    if place.enc != Encoding::Vop3p && !matches!(place.enc, Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopc | Encoding::Sopk) {
        for (wave64, exec) in [(false, 0x6996_5AA5u64), (true, 0xF0F0_0FF0_3C3C_A55Au64)] {
            v.push(Form { salu: false, e64: false, wave64, mods: Mods::default(), exec });
            v.push(Form { salu: false, e64: true, wave64, mods: Mods::default(), exec });
        }
    }
    v.retain(|f| body(op, *f).is_ok());
    v
}

pub fn translate(op: &Op, form: Form) -> Result<(Translated, Vec<String>, Vec<u32>), String> {
    let body = body(op, form)?;
    let d_dwords = op.dst.map_or(0, |t| if t.width() == 64 { 2 } else { 1 });
    let body = if form.exec != 0 && !form.salu {
        let mov = enc::places()["v_mov_b32"].op;
        let smov = enc::places()["s_mov_b32"].op;
        let mut w = Vec::new();
        for r in [prog::DST, prog::DST + 1, 10] {
            w.extend(enc::vop1(mov, r, 255));
            w.push(0x5EED_0000 | u32::from(r));
        }
        w.extend(enc::sop1(smov, 126, 255));
        w.push(form.exec as u32);
        if form.wave64 {
            w.extend(enc::sop1(smov, 127, 255));
            w.push((form.exec >> 32) as u32);
        }
        w.extend(body);
        w.extend(enc::sop1(smov, 126, enc::ic(0) + 65));
        if form.wave64 {
            w.extend(enc::sop1(smov, 127, enc::ic(0) + 65));
        }
        w
    } else {
        body
    };
    let (code, threads) = if form.salu {
        (prog::scalar_program(&body, d_dwords, op.sd), 1)
    } else {
        (prog::program(&body, d_dwords, op.sd), LANES)
    };
    let sp3 = enc::check(&body, form.wave64)?;
    let t = harness::translate(&prog::native_threads(&code, form.wave64, threads)).map_err(|e| format!("translate: {e}"))?;
    Ok((t, sp3, code))
}

fn wmask(w: u32) -> u64 {
    if w >= 64 { !0 } else { (1 << w) - 1 }
}

/// The reference result of one lane: (`d`, `sd`).
pub fn reference(op: &Op, src: &[u64], mode: u32) -> (Option<u64>, Option<u64>) {
    let src: Vec<C> = op.src.iter().zip(src).map(|(t, &x)| C::new(t.width(), u128::from(x & wmask(t.width())))).collect();
    let out = (op.c)(&LaneIn { mode: C::u32(mode), src });
    (out.d.map(|c| c.v as u64), out.sd.map(|c| c.v as u64))
}

/// Runs a batch of up to [`LANES`] cases under `host`: per lane (`d`, `sd`), `None` where
/// the lane did not finish (no marker).
fn execute(t: &Translated, op: &Op, salu: bool, cases: &[Vec<u64>], host: &HostModel, rng_hi: u64, out: &mut Report) -> Result<Vec<Option<(u64, u64)>>, String> {
    if salu {
        let mut v = Vec::with_capacity(cases.len());
        for c in cases {
            v.push(execute_n(t, op, std::slice::from_ref(c), 1, host, rng_hi, out)?[0]);
        }
        return Ok(v);
    }
    execute_n(t, op, cases, LANES, host, rng_hi, out)
}

/// The input records of `cases` (one per lane), flattened.
fn records(op: &Op, cases: &[Vec<u64>], rng_hi: u64) -> Vec<u32> {
    let mut data = vec![0u32; cases.len().max(1) * RECORD_DWORDS];
    for (lane, case) in cases.iter().enumerate() {
        let r = &mut data[lane * RECORD_DWORDS..][..RECORD_DWORDS];
        for (k, (ty, &x)) in op.src.iter().zip(case).enumerate() {
            if *ty == Ty::Bit {
                r[6] = x as u32 & 1;
                continue;
            }
            let x = match ty.width() {
                // The register's other half holds noise, which a 16-bit read must ignore.
                16 => (x & 0xFFFF) | ((rng_hi.rotate_left(lane as u32 * 3 + k as u32) & 0xFFFF) << 16),
                _ => x,
            };
            r[2 * k] = x as u32;
            r[2 * k + 1] = (x >> 32) as u32;
        }
    }
    data
}

/// The (`d`, `sd`) a record holds, `None` without the marker.
fn result_of(r: &[u32]) -> Option<(u64, u64)> {
    (r[11] == MARKER).then(|| (u64::from(r[8]) | u64::from(r[9]) << 32, u64::from(r[10])))
}

/// The reference's answer for a lane that stored no marker (it was off in EXEC at the stores).
pub const NO_RESULT: (Option<u64>, Option<u64>) = (Some(u64::MAX), Some(u64::MAX));

/// rdna2-sem's whole-wave interpreter over the same program and records.
fn wave_reference(code: &[u32], op: &Op, form: Form, cases: &[Vec<u64>], rng_hi: u64) -> Result<Vec<(Option<u64>, Option<u64>)>, String> {
    let data = records(op, cases, rng_hi);
    let mut rec: Vec<[u32; RECORD_DWORDS]> = data.chunks(RECORD_DWORDS).map(|c| c.try_into().expect("record")).collect();
    let shape = |r: &[u32]| match result_of(r) {
        Some((d, sd)) => (op.dst.map(|t| d & wmask(t.width())), op.sd.then_some(sd & 1)),
        None => NO_RESULT,
    };
    if form.salu {
        let mut out = Vec::new();
        for r in rec.iter_mut().take(cases.len()) {
            let mut one = [*r];
            crate::wave_ref::run(code, form.wave64, 1, mode(), &mut one)?;
            out.push(shape(&one[0]));
        }
        return Ok(out);
    }
    crate::wave_ref::run(code, form.wave64, cases.len(), mode(), &mut rec)?;
    Ok(rec.iter().take(cases.len()).map(|r| shape(r)).collect())
}

fn execute_n(t: &Translated, op: &Op, cases: &[Vec<u64>], threads: u32, host: &HostModel, rng_hi: u64, out: &mut Report) -> Result<Vec<Option<(u64, u64)>>, String> {
    let data = records(op, cases, rng_hi);
    let mut buffers = vec![Buffer { key: ResKey::Heap(0), data }];
    let lanes = Lanes { threads: [threads, 1, 1], group: [0; 3], wave: 32 };
    let o = t.run(&lanes, &mut buffers, host)?;
    for d in o.dx_ops {
        if !out.dx_ops.contains(&d) {
            out.dx_ops.push(d);
        }
    }
    if !o.approximate.is_empty() {
        out.approximate = true;
    }
    for u in o.undefined {
        if out.undefined.len() < 8 && !out.undefined.contains(&u) {
            out.undefined.push(u);
        }
    }
    let data = &buffers[0].data;
    Ok((0..cases.len()).map(|lane| result_of(&data[lane * RECORD_DWORDS..][..RECORD_DWORDS])).collect())
}

fn is_nan(t: Ty, x: u64) -> bool {
    match t {
        Ty::F16 => x & 0x7C00 == 0x7C00 && x & 0x3FF != 0,
        Ty::F32 => x & 0x7F80_0000 == 0x7F80_0000 && x & 0x7F_FFFF != 0,
        Ty::F64 => x & 0x7FF0_0000_0000_0000 == 0x7FF0_0000_0000_0000 && x & 0xF_FFFF_FFFF_FFFF != 0,
        Ty::Pk16 => is_nan(Ty::F16, x & 0xFFFF) || is_nan(Ty::F16, x >> 16),
        _ => false,
    }
}

/// Compares one lane: `Some(nan_only)` when they differ (`nan_only`: only in
/// the payload of NaNs both sides give).
fn differs(op: &Op, want: (Option<u64>, Option<u64>), got: (u64, u64)) -> Option<bool> {
    let mut diff = false;
    let mut nan_only = true;
    if let (Some(w), Some(t)) = (want.0, op.dst) {
        let g = got.0 & wmask(t.width());
        if g != w {
            diff = true;
            nan_only &= if t == Ty::Pk16 { pk_nan_only(g, w) } else { is_nan(t, g) && is_nan(t, w) };
        }
    }
    if let Some(w) = want.1
        && got.1 & 1 != w
    {
        diff = true;
        nan_only = false;
    }
    diff.then_some(nan_only)
}

fn pk_nan_only(g: u64, w: u64) -> bool {
    [0, 16].iter().all(|&s| {
        let (a, b) = (g >> s & 0xFFFF, w >> s & 0xFFFF);
        a == b || (is_nan(Ty::F16, a) && is_nan(Ty::F16, b))
    })
}

/// The cases for `op`: every combination of edge values when that is at most
/// `limit_edges`, else random edge combinations, then `random` random cases.
pub fn cases(op: &Op, random: u64, seed: u64) -> Vec<Vec<u64>> {
    cases_capped(op, random, seed, 50_000)
}

/// [`cases`] with at most `cap` edge combinations.
pub fn cases_capped(op: &Op, random: u64, seed: u64, cap: u64) -> Vec<Vec<u64>> {
    let mut r = Rng::new(seed);
    let edges: Vec<Vec<u64>> = op.src.iter().map(|&t| inputs::edges(t)).collect();
    let total: u64 = edges.iter().map(|e| e.len() as u64).product();
    let mut v = Vec::new();
    if total <= cap {
        for mut k in 0..total {
            let mut c = Vec::new();
            for e in &edges {
                c.push(e[(k % e.len() as u64) as usize]);
                k /= e.len() as u64;
            }
            v.push(c);
        }
    } else {
        for _ in 0..cap {
            v.push(edges.iter().map(|e| e[(r.next() % e.len() as u64) as usize]).collect());
        }
    }
    for _ in 0..random {
        v.push(op.src.iter().map(|&t| inputs::random(t, &mut r)).collect());
    }
    v
}

/// Runs `op` in `form` over `cases` and classifies every lane.
/// Where the expected bits come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reference {
    /// The registered lane op on the operands (`rdna2_sem::ops`), MODE = title.
    Lane,
    /// The whole program in rdna2-sem's wave interpreter (modifiers, EXEC, VCC
    /// and the encoding's register rules included).
    Wave,
}

pub fn check(op: &Op, form: Form, cases: &[Vec<u64>], keep_examples: usize) -> Report {
    check_with(op, form, cases, keep_examples, Reference::Lane)
}

pub fn check_with(op: &Op, form: Form, cases: &[Vec<u64>], keep_examples: usize, reference_from: Reference) -> Report {
    let mut rep = Report::default();
    let (t, sp3, code) = match translate(op, form) {
        Ok(x) => x,
        Err(e) => {
            rep.error = Some(e);
            return rep;
        }
    };
    rep.sp3 = sp3;
    let all = models();
    let approximate_def = matches!(op.def, Def::Uf(_));
    let mut hi = Rng::new(0x5151);
    for batch in cases.chunks(LANES as usize) {
        // Whole groups only: a short last batch is padded with its first case (and
        // the padding is not counted).
        let full: Vec<Vec<u64>>;
        let real = batch.len();
        let batch = if real < LANES as usize && !form.salu {
            full = batch.iter().cloned().chain(std::iter::repeat_n(batch[0].clone(), LANES as usize - real)).collect();
            &full[..]
        } else {
            batch
        };
        let noise = hi.next();
        let got = match execute(&t, op, form.salu, batch, &NV_GUESS, noise, &mut rep) {
            Ok(g) => g,
            Err(e) => {
                rep.error = Some(format!("execute: {e}"));
                return rep;
            }
        };
        let want: Vec<_> = match reference_from {
            Reference::Lane => batch.iter().map(|c| reference(op, c, mode())).collect(),
            Reference::Wave => match wave_reference(&code, op, form, batch, noise) {
                Ok(w) => w,
                Err(e) => {
                    rep.error = Some(format!("reference: {e}"));
                    return rep;
                }
            },
        };
        let keep = HostModel { f32_denorm: Denorm::Preserve, ..NV_GUESS };
        let kept = execute(&t, op, form.salu, batch, &keep, noise, &mut Report::default()).ok();
        let mut pending: Vec<usize> = Vec::new();
        for (lane, g) in got.iter().enumerate().take(real) {
            rep.cases += 1;
            match g {
                None if want[lane] == NO_RESULT => *rep.counts.entry(Class::Match).or_default() += 1,
                None => {
                    *rep.counts.entry(Class::Unexplained).or_default() += 1;
                    if rep.examples.len() < keep_examples {
                        rep.examples.push(Example { src: batch[lane].clone(), want_d: want[lane].0, got_d: None, want_sd: want[lane].1, got_sd: None, class: Class::Unexplained });
                    }
                }
                Some(g) => match differs(op, want[lane], *g) {
                    None => {
                        *rep.counts.entry(Class::Match).or_default() += 1;
                        if let Some(Some(k)) = kept.as_ref().map(|k| k[lane])
                            && differs(op, want[lane], k).is_some()
                        {
                            rep.needs_ftz += 1;
                        }
                    }
                    Some(_) => pending.push(lane),
                },
            }
        }
        if pending.is_empty() {
            continue;
        }
        // Other host models, for the lanes that differ.
        let mut explained: Vec<Option<Class>> = vec![None; batch.len()];
        let mut nan_only = vec![true; batch.len()];
        for &lane in &pending {
            if let Some(g) = got[lane]
                && differs(op, want[lane], g) == Some(false)
            {
                nan_only[lane] = false;
            }
        }
        for m in all.iter().skip(1) {
            // Past the one-knob models, lanes that differ only in a NaN's payload are
            // left as such (no model fixes RDNA2's payload rules on a host).
            let far = distance(m) > 1;
            if pending.iter().all(|&l| explained[l].is_some() || (far && nan_only[l])) {
                break;
            }
            let Ok(g2) = execute(&t, op, form.salu, batch, m, noise, &mut Report::default()) else { continue };
            for &lane in &pending {
                if explained[lane].is_some() || (far && nan_only[lane]) {
                    continue;
                }
                if let Some(g) = g2[lane] {
                    match differs(op, want[lane], g) {
                        None => explained[lane] = Some(Class::Host(knobs(m))),
                        Some(_) => {}
                    }
                }
            }
        }
        for &lane in &pending {
            let class = match explained[lane].take() {
                Some(c) => c,
                None if nan_only[lane] => Class::NanPayload,
                None if rep.approximate || approximate_def => Class::Approx,
                None => Class::Unexplained,
            };
            *rep.counts.entry(class.clone()).or_default() += 1;
            let have = rep.examples.iter().filter(|e| e.class == class).count();
            if have < keep_examples {
                let g = got[lane].expect("finished");
                rep.examples.push(Example {
                    src: batch[lane].clone(),
                    want_d: want[lane].0,
                    got_d: op.dst.map(|t| g.0 & wmask(t.width())),
                    want_sd: want[lane].1,
                    got_sd: op.sd.then_some(g.1),
                    class,
                });
            }
        }
    }
    rep.dx_ops.sort_unstable();
    rep
}

/// A whole program through both sides: larp's translation run by the exact
/// executor under `host`, and rdna2-sem's wave interpreter ([`crate::wave_ref`]),
/// each from the records `init` (one per thread). Returns (larp, reference).
pub fn run_both(
    code: &[u32],
    wave64: bool,
    init: &[[u32; RECORD_DWORDS]],
    host: &HostModel,
) -> Result<(Vec<[u32; RECORD_DWORDS]>, Vec<[u32; RECORD_DWORDS]>), String> {
    let threads = init.len() as u32;
    let t = harness::translate(&prog::native_threads(code, wave64, threads)).map_err(|e| format!("translate: {e}"))?;
    let got = run_translated(&t, init, host)?;
    let mut want = init.to_vec();
    crate::wave_ref::run(code, wave64, init.len(), mode(), &mut want)?;
    Ok((got, want))
}

/// [`run_both`]'s larp side, for a translation made once.
pub fn run_translated(t: &Translated, init: &[[u32; RECORD_DWORDS]], host: &HostModel) -> Result<Vec<[u32; RECORD_DWORDS]>, String> {
    let data: Vec<u32> = init.iter().flatten().copied().collect();
    let mut buffers = vec![Buffer { key: ResKey::Heap(0), data }];
    let lanes = Lanes { threads: [init.len() as u32, 1, 1], group: [0; 3], wave: 32 };
    t.run(&lanes, &mut buffers, host)?;
    Ok(buffers[0].data.chunks(RECORD_DWORDS).map(|c| c.try_into().expect("record")).collect())
}
