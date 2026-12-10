//! T3 bring-up on synthetic programs only: a synthetic GFX10 compute container (one
//! `s_endpgm`, the same layout larp-shader's page-boundary tests build) is translated as
//! usual, and a hand-built DIR body goes into its module at the bridge. Checks: the
//! structural verifier passes, the container's interface (every part but the body, every
//! `HostShader` field) is byte-identical to the reference, and the output is written for
//! `dxv` when `LARP_DECOMP_DXV_OUT` names a directory.

use larp_decomp::candidate::{At, candidate_alu, interface_diff};
use larp_decomp::ir::{Cc, Function, Inst, Op, Origin, Region, Round, Scalar, Ty, Uniformity, V, VarKind};

const S_ENDPGM: u32 = 0xBF81_0000;

fn container(code: &[u32], vgprs: u16, rsrc2: u32, threads: [u32; 3]) -> Vec<u8> {
    fn word(bytes: &mut [u8], at: usize, value: u32) {
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    fn qword(bytes: &mut [u8], at: usize, value: u64) {
        bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }
    const COMPUTE_RECORD: usize = 0x68;
    const STAGE_DATA: usize = COMPUTE_RECORD + 0x54;
    const ROOT_LAYOUT: usize = STAGE_DATA + 0x34;
    const CODE: usize = ROOT_LAYOUT + 20;
    let mut payload = vec![0; CODE];
    qword(&mut payload, 0, 6);
    for slot in [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48] {
        qword(&mut payload, slot, 0xDEAD_BEEF_DEAD_BEEF);
    }
    qword(&mut payload, 0x60, COMPUTE_RECORD as u64);
    qword(&mut payload, COMPUTE_RECORD, CODE as u64);
    qword(&mut payload, COMPUTE_RECORD + 8, (code.len() * 4) as u64);
    word(&mut payload, COMPUTE_RECORD + 0x14, 1 << 5);
    qword(&mut payload, COMPUTE_RECORD + 0x28, ROOT_LAYOUT as u64);
    word(&mut payload, COMPUTE_RECORD + 0x38, 1);
    word(&mut payload, COMPUTE_RECORD + 0x50, u32::from(vgprs));
    word(&mut payload, STAGE_DATA + 0x24, rsrc2);
    for (axis, size) in threads.into_iter().enumerate() {
        word(&mut payload, STAGE_DATA + 0x28 + 4 * axis, size);
    }
    word(&mut payload, ROOT_LAYOUT + 8, 4);
    payload.extend(code.iter().flat_map(|w| w.to_le_bytes()));
    let mut fssm = b"FSSM".to_vec();
    fssm.extend(0x101_u32.to_le_bytes());
    fssm.extend((payload.len() as u64).to_le_bytes());
    fssm.extend(payload);
    let mut compressed = vec![0; zlib_rs::compress_bound(fssm.len())];
    let (packed, status) = zlib_rs::compress_slice(&mut compressed, &fssm, Default::default());
    assert_eq!(status, zlib_rs::ReturnCode::Ok);
    const DXIL_PART: usize = 36;
    const PART_DATA: usize = DXIL_PART + 8;
    const XDAT: usize = PART_DATA + 24;
    const NATIVE_BLOB: usize = XDAT + 24;
    let mut c = vec![0; NATIVE_BLOB];
    c[..4].copy_from_slice(b"DXBC");
    word(&mut c, 20, 1);
    word(&mut c, 28, 1);
    word(&mut c, 32, DXIL_PART as u32);
    c[DXIL_PART..DXIL_PART + 4].copy_from_slice(b"DXIL");
    word(&mut c, PART_DATA, 0x50066);
    c[PART_DATA + 8..PART_DATA + 12].copy_from_slice(b"DXIL");
    word(&mut c, PART_DATA + 12, 0x106);
    c[XDAT..XDAT + 4].copy_from_slice(b"XDAT");
    word(&mut c, XDAT + 4, 1);
    word(&mut c, XDAT + 8, 0x24);
    word(&mut c, XDAT + 12, 0x0d);
    word(&mut c, XDAT + 16, (NATIVE_BLOB - PART_DATA) as u32);
    word(&mut c, XDAT + 20, (24 + packed.len()) as u32);
    c.extend(b"XBCH");
    c.extend(3_u32.to_le_bytes());
    c.extend((packed.len() as u64).to_le_bytes());
    c.extend((fssm.len() as u64).to_le_bytes());
    c.extend_from_slice(packed);
    let size = c.len().next_multiple_of(4);
    c.resize(size, 0);
    word(&mut c, 24, size as u32);
    word(&mut c, DXIL_PART + 4, (size - PART_DATA) as u32);
    word(&mut c, PART_DATA + 4, ((size - PART_DATA) / 4) as u32);
    c
}

/// A DIR builder for tests.
struct B {
    f: Function,
    stack: Vec<Vec<Region>>,
    cur: Vec<Inst>,
}

impl B {
    fn new() -> B {
        B { f: Function::new(false), stack: vec![Vec::new()], cur: Vec::new() }
    }
    fn flush(&mut self) {
        if !self.cur.is_empty() {
            let is = std::mem::take(&mut self.cur);
            self.stack.last_mut().unwrap().push(Region::Block(is));
        }
    }
    fn op(&mut self, op: Op, ty: Ty, args: &[V]) -> V {
        let d = self.f.new_value(ty, Uniformity::Varying);
        self.cur.push(Inst { op, ty, dst: Some(d), args: args.to_vec(), origin: Origin::NONE });
        d
    }
    fn void(&mut self, op: Op, args: &[V]) {
        self.cur.push(Inst { op, ty: Ty::VOID, dst: None, args: args.to_vec(), origin: Origin::NONE });
    }
    fn k32(&mut self, x: u32) -> V {
        self.op(Op::Const(vec![u64::from(x)]), Ty::I32, &[])
    }
    fn kf(&mut self, x: f32) -> V {
        self.op(Op::Const(vec![u64::from(x.to_bits())]), Ty::F32, &[])
    }
    fn open(&mut self) {
        self.flush();
        self.stack.push(Vec::new());
    }
    fn close(&mut self) -> Vec<Region> {
        self.flush();
        self.stack.pop().unwrap()
    }
    fn region(&mut self, r: Region) {
        self.flush();
        self.stack.last_mut().unwrap().push(r);
    }
    fn finish(mut self) -> Function {
        self.flush();
        self.f.body = self.stack.pop().unwrap();
        self.f
    }
}

/// ALU of every class, a branch with a variable merge, and a counted loop.
fn alu_program() -> Function {
    let mut b = B::new();
    let x = b.k32(0x1234_5678);
    let y = b.k32(7);
    let s = b.op(Op::IAdd, Ty::I32, &[x, y]);
    let sh = b.op(Op::Shl, Ty::I32, &[s, y]);
    let e = b.op(Op::Bfe { signed: false }, Ty::I32, &[sh, y, y]);
    let hi = b.op(Op::IMul { hi: false, signed: false }, Ty::I32, &[e, x]);
    let c = b.op(Op::AddCarry, Ty::I1, &[hi, x]);
    let f = b.op(Op::IToF { signed: false }, Ty::F32, &[hi]);
    let half = b.kf(0.5);
    let m = b.op(Op::MulLegacy, Ty::F32, &[f, half]);
    let n = b.op(Op::FNeg, Ty::F32, &[m]);
    let med = b.op(Op::FMad, Ty::F32, &[n, half, f]);
    let r = b.op(Op::FRound(Round::Down), Ty::F32, &[med]);
    let i = b.op(Op::FToI { signed: true }, Ty::I32, &[r]);
    let v = b.f.new_var(Ty::I32, VarKind::Flag);
    b.void(Op::VarSet(v), &[i]);
    b.open();
    let t = b.op(Op::Xor, Ty::I32, &[i, x]);
    b.void(Op::VarSet(v), &[t]);
    let then = b.close();
    b.region(Region::If { cond: c, then, els: Vec::new() });
    // for (k = 0; k < 7; k++) acc = acc * 3 + k
    let k = b.f.new_var(Ty::I32, VarKind::Flag);
    let zero = b.k32(0);
    b.void(Op::VarSet(k), &[zero]);
    b.open();
    let kv = b.op(Op::VarGet(k), Ty::I32, &[]);
    let done = b.op(Op::ICmp(Cc::Ge), Ty::I1, &[kv, y]);
    b.open();
    b.region(Region::Break);
    let brk = b.close();
    b.region(Region::If { cond: done, then: brk, els: Vec::new() });
    let acc = b.op(Op::VarGet(v), Ty::I32, &[]);
    let three = b.k32(3);
    let p = b.op(Op::IMul { hi: false, signed: false }, Ty::I32, &[acc, three]);
    let q = b.op(Op::IAdd, Ty::I32, &[p, kv]);
    b.void(Op::VarSet(v), &[q]);
    let one = b.k32(1);
    let k2 = b.op(Op::IAdd, Ty::I32, &[kv, one]);
    b.void(Op::VarSet(k), &[k2]);
    let body = b.close();
    b.region(Region::Loop(body));
    let out = b.op(Op::VarGet(v), Ty::I32, &[]);
    let vec = b.op(Op::Vector, Ty::v(Scalar::I32, 2), &[out, x]);
    let fl = b.op(Op::Bitcast, Ty::v(Scalar::F32, 2), &[vec]);
    let _ = b.op(Op::Extract(1), Ty::F32, &[fl]);
    b.finish()
}

fn reference_container() -> Vec<u8> {
    container(&[S_ENDPGM], 4, 4 << 1, [64, 1, 1])
}

fn dump(name: &str, dxil: &[u8]) {
    if let Ok(dir) = std::env::var("LARP_DECOMP_DXV_OUT") {
        std::fs::write(format!("{dir}/{name}.dxil"), dxil).unwrap();
    }
}

#[test]
fn alu_program_emits_verified_with_the_reference_interface() {
    let c = reference_container();
    let reference = larp_shader::emit::translate(&c).expect("reference translation");
    for at in [At::AfterCleanUp, At::BeforeCleanUp] {
        let cand = candidate_alu(&c, alu_program(), at, None).expect("candidate");
        assert_eq!(cand.verified, Ok(()), "{at:?}");
        assert!(cand.emit.insts > 30, "{at:?}: {} insts", cand.emit.insts);
        assert_eq!(interface_diff(&reference, &cand.shader), Vec::<String>::new(), "{at:?}");
        assert_ne!(reference.dxil, cand.shader.dxil);
        dump(&format!("alu-{at:?}"), &cand.shader.dxil);
        eprintln!("{at:?}: rules {:?}", cand.emit.rules);
    }
    dump("reference", &reference.dxil);
}

/// 64-bit and 16-bit values in the body change the container's feature flags (SFI0): the
/// interface check must catch it (such a candidate falls back unless the reference
/// declares the same features).
#[test]
fn new_features_show_in_the_interface_diff() {
    let mut b = B::new();
    let x = b.k32(3);
    let vec = b.op(Op::Vector, Ty::v(Scalar::I32, 2), &[x, x]);
    let as64 = b.op(Op::Bitcast, Ty::I64, &[vec]);
    let back = b.op(Op::Bitcast, Ty::v(Scalar::F16, 4), &[as64]);
    let _ = b.op(Op::Extract(3), Ty::F16, &[back]);
    let _ = b.op(Op::IMul { hi: true, signed: true }, Ty::I32, &[x, x]);
    let c = reference_container();
    let reference = larp_shader::emit::translate(&c).unwrap();
    let cand = candidate_alu(&c, b.finish(), At::AfterCleanUp, None).expect("candidate");
    assert_eq!(cand.verified, Ok(()));
    assert_eq!(interface_diff(&reference, &cand.shader), vec!["part SFI0 differs".to_owned()]);
    dump("features", &cand.shader.dxil);
}

#[test]
fn a_machine_op_falls_back_whole() {
    let mut b = B::new();
    let x = b.k32(1);
    let inst = larp_shader::gfx10::decode(&S_ENDPGM.to_le_bytes()).unwrap().remove(0);
    b.void(Op::Machine(Box::new(inst)), &[x]);
    let r = candidate_alu(&reference_container(), b.finish(), At::AfterCleanUp, None);
    assert!(matches!(r, Err(larp_decomp::candidate::CandidateError::Emit(larp_decomp::emit_dxil::EmitError::Machine(_)))));
}

#[test]
fn wave_ops_emit_and_verify() {
    let mut b = B::new();
    let x = b.k32(5);
    let lane = b.op(Op::LaneId, Ty::I32, &[]);
    let odd = b.op(Op::And, Ty::I32, &[lane, x]);
    let zero = b.k32(0);
    let c = b.op(Op::ICmp(Cc::Ne), Ty::I1, &[odd, zero]);
    let bal = b.op(Op::Ballot, Ty::I32, &[c]);
    let any = b.op(Op::WaveAny, Ty::I1, &[c]);
    let first = b.op(Op::ReadFirstLane, Ty::I32, &[bal]);
    let _ = b.op(Op::Select, Ty::I32, &[any, first, lane]);
    let cand = candidate_alu(&reference_container(), b.finish(), At::AfterCleanUp, None).expect("candidate");
    assert_eq!(cand.verified, Ok(()));
    assert!(cand.emit.wave_ops);
    dump("wave", &cand.shader.dxil);
    let reference = larp_shader::emit::translate(&reference_container()).unwrap();
    eprintln!("wave interface diff: {:?}", interface_diff(&reference, &cand.shader));
}

/// The emitted body through larp-midir's passes: still verified, dxv-clean (checked by
/// the dxv dump), the same interface, and no bigger.
#[test]
fn midir_passes_run_on_the_emitted_body() {
    let c = reference_container();
    let reference = larp_shader::emit::translate(&c).unwrap();
    for mode in [larp_midir::Mode::Size, larp_midir::Mode::Auto] {
        // (no reference lowering here: NoEnv; ISA ops use their exact native forms)
        let cand = candidate_alu(&c, alu_program(), At::AfterCleanUp, Some(mode)).expect("candidate");
        assert_eq!(cand.opt_refused, None, "{mode:?}");
        assert_eq!(cand.verified, Ok(()), "{mode:?}");
        assert_eq!(interface_diff(&reference, &cand.shader), Vec::<String>::new());
        assert!(cand.candidate_insts <= cand.emitted_insts, "{mode:?}: {} > {}", cand.candidate_insts, cand.emitted_insts);
        eprintln!("{mode:?}: emitted {} -> {} after midir", cand.emitted_insts, cand.candidate_insts);
        dump(&format!("midir-{mode:?}"), &cand.shader.dxil);
    }
}

/// T2's `facts_native`: a min/max whose fixup its facts discharged is emitted bare (no
/// reference lowering needed); without the mark it is the reference's own lowering of
/// `v_max_f32`, with the signed-zero order (more instructions).
#[test]
fn discharged_min_max_emit_bare() {
    let mut b = B::new();
    let lane = b.op(Op::LaneId, Ty::I32, &[]);
    let x = b.op(Op::IToF { signed: false }, Ty::F32, &[lane]);
    let k = b.kf(-2.5);
    let y = b.op(Op::FAdd, Ty::F32, &[x, k]);
    let m = b.op(Op::FMax { ieee: true }, Ty::F32, &[x, y]);
    let mut f = b.finish();
    let c = reference_container();
    // Unmarked: the reference's own form (lower.rs `max_min`, DXIL max plus the ±0 order).
    let full = candidate_alu(&c, f.clone(), At::AfterCleanUp, None).expect("candidate");
    assert_eq!(full.verified, Ok(()));
    assert_eq!(full.emit.discharged, 0);
    assert!(full.emit.rules.contains(&larp_decomp::emit_dxil::Rule::FMinMaxReference));
    f.facts_native.insert(m);
    let cand = candidate_alu(&c, f, At::AfterCleanUp, None).expect("candidate");
    assert_eq!(cand.verified, Ok(()));
    assert_eq!(cand.emit.discharged, 1);
    assert!(cand.emit.insts < full.emit.insts, "{} vs {}", cand.emit.insts, full.emit.insts);
}

/// `v_cvt_[iu]32_f32` emits as the reference lowers it: one `fpto[su]i` (D3D's conversion
/// saturates, NaN → 0), no range guard around it (a guard is code the reference lacks, and
/// where DXIL leaves the out-of-range result to the driver, a different function; HOME-2994's
/// strict differential flagged exactly that).
#[test]
fn float_to_int_is_one_conversion() {
    let emitted = |with: bool| {
        let mut b = B::new();
        let x = b.kf(25833.5);
        if with {
            let _ = b.op(Op::FToI { signed: false }, Ty::I32, &[x]);
            let _ = b.op(Op::FToI { signed: true }, Ty::I32, &[x]);
        }
        candidate_alu(&reference_container(), b.finish(), At::AfterCleanUp, None).expect("candidate").emit.insts
    };
    assert_eq!(emitted(true), emitted(false) + 2);
}

/// `ReadFirstWhere` (the wave's value of a scalar after a divergent join): the lowest
/// active lane with the condition, then its value; verified, wave ops declared.
#[test]
fn read_first_where_emits_and_verifies() {
    let mut b = B::new();
    let one = b.k32(1);
    let lane = b.op(Op::LaneId, Ty::I32, &[]);
    let odd = b.op(Op::And, Ty::I32, &[lane, one]);
    let zero = b.k32(0);
    let c = b.op(Op::ICmp(Cc::Ne), Ty::I1, &[odd, zero]);
    let x = b.op(Op::IAdd, Ty::I32, &[lane, one]);
    let w = b.op(Op::ReadFirstWhere, Ty::I32, &[c, x]);
    let f = b.op(Op::Bitcast, Ty::F32, &[x]);
    let wf = b.op(Op::ReadFirstWhere, Ty::F32, &[c, f]);
    let wb = b.op(Op::ReadFirstWhere, Ty::I1, &[c, c]);
    let back = b.op(Op::Bitcast, Ty::I32, &[wf]);
    let s = b.op(Op::Select, Ty::I32, &[wb, w, back]);
    let v = b.f.new_var(Ty::I32, VarKind::Flag);
    b.void(Op::VarSet(v), &[s]);
    let cand = candidate_alu(&reference_container(), b.finish(), At::AfterCleanUp, None).expect("candidate");
    assert_eq!(cand.verified, Ok(()));
    assert!(cand.emit.wave_ops);
}

/// An environment that gives every loop the reference's iteration limit.
struct Limited(u32, bool);

impl larp_decomp::emit_dxil::Env for Limited {
    fn emit(
        &mut self,
        _: &mut larp_decomp::emit_dxil::Emitter<'_, '_>,
        inst: &Inst,
        _: &[Vec<larp_shader::emit::decomp_bridge::Val>],
    ) -> larp_decomp::emit_dxil::Result<Vec<larp_shader::emit::decomp_bridge::Val>> {
        Err(larp_decomp::emit_dxil::EmitError::Env(format!("{:?}", inst.op)))
    }
    fn loop_limit(&mut self, _: &std::collections::BTreeSet<u32>) -> larp_decomp::emit_dxil::Result<Option<(u32, bool)>> {
        Ok(Some((self.0, self.1)))
    }
}

/// A loop the reference limits gets the same counter: a phi, an add and an unsigned
/// compare on the back edge, and one shared block the stopped lanes leave through (a
/// discard first where the program is a pixel one); verified.
#[test]
fn loop_limit_counts_the_back_edge() {
    let c = reference_container();
    let plain = larp_decomp::candidate::candidate(&c, alu_program(), At::AfterCleanUp, None, Box::new(larp_decomp::emit_dxil::NoEnv))
        .expect("candidate");
    for (discards, more) in [(false, 4), (true, 5)] {
        let limited = larp_decomp::candidate::candidate(&c, alu_program(), At::AfterCleanUp, None, Box::new(Limited(128, discards)))
            .expect("candidate");
        assert_eq!(limited.verified, Ok(()));
        assert!(limited.emit.rules.contains(&larp_decomp::emit_dxil::Rule::LoopLimit));
        // phi, add, icmp; the abort block's return (and its discard)
        assert_eq!(limited.emit.insts, plain.emit.insts + more, "discards {discards}");
    }
}
