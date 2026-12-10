//! The lift against the ISA: each synthetic program runs on rdna2-sem's reference
//! interpreter (HOME-2982/HOME-3029) and as lifted DIR on `eval`, from the same register
//! inputs, and every lane's buffer stores (address, data) must match in order.

mod programs;

use std::collections::BTreeMap;

use larp_decomp::eval::{Eval, Memory};
use larp_decomp::ir::Op;
use larp_decomp::lift::{LiftInput, lift};
use larp_shader::gfx10::{Fields, Instruction, Operand};
use larp_shader::ir::Reg;
use rdna2_sem::C;
use rdna2_sem::wave::{self, Ext, Unsupported, Wave};

const NVGPR: usize = 16;

/// Inputs: VGPRs alternate small floats and small integers; SGPRs small integers.
fn input(reg: Reg, lane: u32, seed: u32, lanes: u32) -> u32 {
    let h = |x: u32| {
        let mut z = x.wrapping_mul(0x9E37_79B9) ^ seed.wrapping_mul(0x85EB_CA6B);
        z ^= z >> 15;
        z = z.wrapping_mul(0x2C1B_3C6D);
        z ^ (z >> 12)
    };
    match reg {
        Reg::S(126) => u32::MAX,
        Reg::S(127) => if lanes == 64 { u32::MAX } else { 0 },
        Reg::S(c) => h(u32::from(c)) % 13,
        Reg::V(r) => {
            let x = h(1000 + u32::from(r) * 64 + lane);
            if r % 2 == 0 { ((x % 2000) as f32 / 250.0 - 4.0).to_bits() } else { x % 7 }
        }
        Reg::Scc => 0,
    }
}

fn load_data(addr: u32, k: u32) -> u32 {
    addr.wrapping_mul(2_654_435_761).wrapping_add(k)
}

/// (lane, address, dwords) of every store, per lane in order.
type Log = BTreeMap<u32, Vec<(u32, Vec<u32>)>>;

struct IsaMem(Log);

impl Ext<C> for IsaMem {
    fn exec(&mut self, w: &mut Wave<C>, inst: &Instruction, f: &Fields) -> Option<Result<(), Unsupported>> {
        let Fields::Buffer { data: Some(Operand::Vector { reg: d, dwords }), addr, soffset, offset, offen, idxen: false, .. } = f else {
            return None;
        };
        let name = inst.name().unwrap_or("");
        let so = match *soffset {
            Operand::Scalar { code, .. } => w.su(code),
            Operand::Const(c) if c >= 128 && c <= 192 => u32::from(c) - 128,
            _ => 0,
        };
        let exec = w.exec_u();
        for l in 0..w.lanes {
            if exec >> l & 1 == 0 {
                continue;
            }
            let v = match (offen, addr) {
                (true, Operand::Vector { reg, .. }) => w.vu(usize::from(*reg), l),
                _ => 0,
            };
            let a = u32::from(*offset).wrapping_add(v).wrapping_add(so);
            if name.starts_with("buffer_store") {
                let data = (0..*dwords).map(|k| w.vu(usize::from(*d + k), l)).collect();
                self.0.entry(l).or_default().push((a, data));
            } else if name.starts_with("buffer_load") {
                for k in 0..*dwords {
                    if w.set_v(usize::from(*d + k), l, C::u32(load_data(a, u32::from(k)))).is_err() {
                        return Some(Err(Unsupported("a load past the VGPRs".into())));
                    }
                }
            } else {
                return None;
            }
        }
        Some(Ok(()))
    }
}

struct DirMem(Log);

impl Memory for DirMem {
    fn load(&mut self, op: &Op, _: u32, args: &[Vec<u64>], n: usize) -> Vec<u32> {
        let a = addr(op, args, false);
        (0..n as u32).map(|k| load_data(a, k)).collect()
    }
    fn store(&mut self, op: &Op, lane: u32, args: &[Vec<u64>]) {
        let a = addr(op, args, true);
        let data = args.last().expect("data").iter().map(|&x| x as u32).collect();
        self.0.entry(lane).or_default().push((a, data));
    }
}

/// The buffer address the tests' memory model uses: imm offset + voffset + soffset.
fn addr(op: &Op, args: &[Vec<u64>], store: bool) -> u32 {
    let (Op::Load { addr, .. } | Op::Store { addr, .. }) = op else { panic!("{op:?}") };
    let end = args.len() - usize::from(store);
    let so = args[end - 1][0] as u32;
    let v = if addr.offen { args[1][0] as u32 } else { 0 };
    (addr.offset as u32).wrapping_add(v).wrapping_add(so)
}

fn check(words: &[u32], wave64: bool) {
    let lanes = if wave64 { 64 } else { 32 };
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = larp_shader::ir::build(&code, wave64, NVGPR as u16).expect("ir::build");
    let st = larp_shader::structure::structure(&p).expect("structure");
    let l = lift(&LiftInput { program: &p, structured: &st, native: None, io: None, resources: None }).expect("lift");
    assert_eq!(l.function.machine_ops(), 0);
    for seed in 0..8u32 {
        let mut w = Wave::new(lanes, NVGPR, 0xF0 | 1 << 9);
        for c in 0..126u8 {
            w.sgpr[usize::from(c)] = C::u32(input(Reg::S(c), 0, seed, lanes));
        }
        for r in 0..NVGPR as u8 {
            for ln in 0..lanes {
                w.set_v(usize::from(r), ln, C::u32(input(Reg::V(r), ln, seed, lanes))).expect("vgpr");
            }
        }
        let mut isa = IsaMem(Log::new());
        wave::run_ext(&mut w, &code, 0, 100_000, &mut isa).expect("ISA run");
        let inputs = move |r: Reg, ln: u32| input(r, ln, seed, lanes);
        let mut mem = DirMem(Log::new());
        Eval::new(&l.function, lanes, &inputs, &mut mem).run().expect("DIR run");
        assert!(!isa.0.is_empty(), "the program stores nothing");
        assert_eq!(isa.0, mem.0, "seed {seed}:\n{}", l.function);
    }
}

#[test]
fn divergent_if() {
    check(programs::DIVERGENT_IF, false);
}

#[test]
fn if_else() {
    check(programs::IF_ELSE, false);
}

#[test]
fn uniform_loop() {
    check(programs::UNIFORM_LOOP, false);
}

#[test]
fn divergent_loop() {
    check(programs::DIVERGENT_LOOP, false);
}

// pairs64 waits for rdna2-sem's f64 conversions (v_cvt_f64_f32 is not in it yet).

#[test]
fn guarded_w64() {
    check(programs::GUARDED_W64, true);
}

#[test]
fn scalar_in_divergent() {
    check(programs::SCALAR_IN_DIVERGENT, false);
}

#[test]
fn scalar_if_else() {
    check(programs::SCALAR_IF_ELSE, false);
}

#[test]
fn scalar_out_of_loop() {
    check(programs::SCALAR_OUT_OF_LOOP, false);
}
