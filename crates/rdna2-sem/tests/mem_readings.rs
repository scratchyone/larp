// SPDX-License-Identifier: GPL-3.0-or-later
//! The symbolic reading of every memory opcode, evaluated, equals the concrete
//! reading: VDATA/SDATA results, the effect log, exports, and memory read back at
//! every written address, on random inputs (addresses chosen to collide).

use rdna2_sem::bv::{Bv, C, S};
use rdna2_sem::mem::{
    self, Class, MemState, Policy, WaveIn, buffer::BufFields, buffer::BufLane, ds::DsFields,
    ds::DsLane, export::ExpFields, flat::FlatFields, flat::FlatLane, image::ImgFields,
    image::ImgLane,
};
use std::collections::HashMap;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn bit(&mut self) -> bool {
        self.next() & 1 != 0
    }
}

/// Configuration of one instruction instance (the encoding's concrete fields).
#[derive(Clone, Debug)]
enum Cfg {
    Smem,
    Buf(BufFields),
    Global(FlatFields),
    Ds(DsFields),
    Img(ImgFields),
    Exp(ExpFields),
}

/// A source of named inputs: variables (symbolic) or random values (concrete).
trait Src<B: Bv> {
    fn get(&mut self, name: &str, w: u32, kind: u8) -> B;
}

struct Sym;
impl Src<S> for Sym {
    fn get(&mut self, name: &str, w: u32, _: u8) -> S {
        S::var(name, w)
    }
}

struct Conc<'a> {
    rng: &'a mut Rng,
    env: HashMap<String, C>,
}

/// kinds: 0 any, 1 small address/offset, 2 V#/T# dword i (name says), 3 exec.
impl Src<C> for Conc<'_> {
    fn get(&mut self, name: &str, w: u32, kind: u8) -> C {
        let r = self.rng.next() as u128 | (self.rng.next() as u128) << 64;
        let v = match kind {
            1 => (self.rng.below(48) * if self.rng.below(4) == 0 { 1 } else { 4 }) as u128,
            2 => {
                let i: usize = name.rsplit('_').next().unwrap().parse().unwrap();
                let fmts = rdna2_sem::mem::format::known();
                match i {
                    0 => self.rng.below(64) as u128 * 4,
                    1 => (self.rng.below(4) << 16 | self.rng.below(2) << 31) as u128,
                    2 => self.rng.below(300) as u128,
                    3 => {
                        let f = if self.rng.below(8) == 0 {
                            self.rng.below(128)
                        } else {
                            fmts[self.rng.below(fmts.len() as u64) as usize] as u64
                        };
                        let sel = self.rng.below(1 << 12);
                        (sel | (f & 0x7f) << 12
                            | self.rng.below(4) << 21
                            | self.rng.below(2) << 23
                            | self.rng.below(4) << 28) as u128
                    }
                    _ => r,
                }
            }
            3 => r,
            _ => {
                if self.rng.below(3) == 0 {
                    r & 0xffff_ffff_0000_0000_0000_0000_ffff_ffff
                } else {
                    r
                }
            }
        };
        let c = C::new(w, v & rdna2_sem::bv::mask(w));
        self.env.insert(name.to_string(), c);
        c
    }
}

fn t_sharp<B: Bv>(src: &mut dyn Src<B>, rng_fmt: bool) -> [B; 8] {
    let _ = rng_fmt;
    std::array::from_fn(|i| src.get(&format!("t_{i}"), 32, 0))
}

/// Runs the instruction on one reading; returns every observable value.
fn exec<B: Bv>(op: &'static str, cfg: &Cfg, lanes: u32, src: &mut dyn Src<B>) -> Vec<B> {
    let mut st: MemState<B> = MemState::new(256, Policy::RDNA2);
    let w = WaveIn {
        lanes,
        exec: src.get("exec", lanes, 3),
        m0: src.get("m0", 32, 1),
    };
    let mut out = Vec::new();
    match cfg {
        Cfg::Smem => {
            let n = if op.starts_with("s_buffer") { 4 } else { 2 };
            let base: Vec<B> = (0..n)
                .map(|i| src.get(&format!("v_{i}"), 32, if n == 4 { 2 } else { 1 }))
                .collect();
            let so = src.get("soff", 32, 1);
            out.extend(mem::smem::smem(&st, op, &base, 12, &so).unwrap());
        }
        Cfg::Buf(f) => {
            let rsrc: [B; 4] = std::array::from_fn(|i| src.get(&format!("v_{i}"), 32, 2));
            let so = src.get("soff", 32, 1);
            let nd = mem::buffer::vdata_dwords(op, f).unwrap();
            let lanes_in: Vec<BufLane<B>> = (0..lanes)
                .map(|l| BufLane {
                    vaddr: (0..mem::buffer::vaddr_dwords(f))
                        .map(|j| src.get(&format!("a{l}_{j}"), 32, 1))
                        .collect(),
                    vdata: (0..nd)
                        .map(|j| src.get(&format!("d{l}_{j}"), 32, 0))
                        .collect(),
                })
                .collect();
            let r = mem::buffer::buffer(&mut st, &w, op, f, &rsrc, &so, &lanes_in).unwrap();
            out.extend(r.into_iter().flatten());
        }
        Cfg::Global(f) => {
            let (na, nd, nv) = mem::flat::shape(op, f).unwrap();
            let s = [src.get("s_0", 32, 1), src.get("s_1", 32, 1)];
            let lanes_in: Vec<FlatLane<B>> = (0..lanes)
                .map(|l| FlatLane {
                    vaddr: (0..na)
                        .map(|j| src.get(&format!("a{l}_{j}"), 32, 1))
                        .collect(),
                    vdata: (0..nd)
                        .map(|j| src.get(&format!("d{l}_{j}"), 32, 0))
                        .collect(),
                    vdst: (0..nv)
                        .map(|j| src.get(&format!("o{l}_{j}"), 32, 0))
                        .collect(),
                })
                .collect();
            let r =
                mem::flat::global(&mut st, &w, op, f, f.saddr.then_some(&s), &lanes_in).unwrap();
            out.extend(r.into_iter().flatten());
        }
        Cfg::Ds(f) => {
            let (d0, d1, nv) = mem::ds::shape(op).unwrap();
            let lanes_in: Vec<DsLane<B>> = (0..lanes)
                .map(|l| DsLane {
                    addr: src.get(&format!("a{l}"), 32, 1),
                    data0: (0..d0)
                        .map(|j| src.get(&format!("d{l}_{j}"), 32, 0))
                        .collect(),
                    data1: (0..d1)
                        .map(|j| src.get(&format!("e{l}_{j}"), 32, 0))
                        .collect(),
                    vdst: (0..nv)
                        .map(|j| src.get(&format!("o{l}_{j}"), 32, 0))
                        .collect(),
                })
                .collect();
            let r = mem::ds::ds(&mut st, &w, op, f, &lanes_in).unwrap();
            out.extend(r.into_iter().flatten());
        }
        Cfg::Img(f) => {
            let t = t_sharp(src, true);
            let s: [B; 4] = std::array::from_fn(|i| src.get(&format!("s_{i}"), 32, 0));
            let na = mem::image::layout(op, f.dim, f.a16).unwrap().dwords();
            let nd = mem::image::vdata_dwords(op, f).unwrap();
            let lanes_in: Vec<ImgLane<B>> = (0..lanes)
                .map(|l| ImgLane {
                    addr: (0..na)
                        .map(|j| src.get(&format!("a{l}_{j}"), 32, 1))
                        .collect(),
                    vdata: (0..nd)
                        .map(|j| src.get(&format!("d{l}_{j}"), 32, 0))
                        .collect(),
                })
                .collect();
            let r = mem::image::image(&mut st, &w, op, f, &t, Some(&s), &lanes_in).unwrap();
            out.extend(r.into_iter().flatten());
        }
        Cfg::Exp(f) => {
            let vs: [Option<Vec<B>>; 4] = std::array::from_fn(|i| {
                Some(
                    (0..lanes)
                        .map(|l| src.get(&format!("x{i}_{l}"), 32, 0))
                        .collect(),
                )
            });
            mem::export::export(&mut st, &w, f, vs);
            for e in &st.exports {
                out.push(e.exec.clone());
                for d in e.data.iter().flatten() {
                    out.extend(d.iter().cloned());
                }
            }
        }
    }
    let effects = st.effects.clone();
    for e in &effects {
        out.push(e.en.clone());
        out.extend(e.addr.iter().cloned());
        out.push(e.data.clone());
        match e.space {
            mem::Space::Global => out.push(st.global.read(&e.addr[0], 4)),
            mem::Space::Lds => out.push(st.lds.read(&e.addr[0], 4)),
            mem::Space::Image => out.push(st.images.read(&e.addr)),
        }
    }
    out
}

fn configs(op: &mem::MemOp, rng: &mut Rng) -> Vec<Cfg> {
    let mut v = Vec::new();
    match op.class {
        Class::Smem => v.push(Cfg::Smem),
        Class::Buffer | Class::Tbuffer => {
            for i in 0..4 {
                let format = (op.class == Class::Tbuffer).then(|| {
                    let k = rdna2_sem::mem::format::known();
                    k[rng.below(k.len() as u64) as usize] as u8
                });
                v.push(Cfg::Buf(BufFields {
                    offset: rng.below(4096) as u16 & !3,
                    offen: i & 1 != 0,
                    idxen: i & 2 != 0,
                    glc: rng.bit(),
                    tfe: rng.bit(),
                    format,
                    ..Default::default()
                }));
            }
        }
        Class::Global => {
            for i in 0..2 {
                v.push(Cfg::Global(FlatFields {
                    offset: (rng.below(4096) as i16) - 2048,
                    saddr: i == 1,
                    glc: rng.bit(),
                    ..Default::default()
                }));
            }
        }
        Class::Ds => {
            for _ in 0..2 {
                let o = rng.below(4) as u8;
                v.push(Cfg::Ds(DsFields {
                    offset0: o,
                    offset1: if rng.bit() { o } else { rng.below(4) as u8 },
                    gds: false,
                }));
            }
        }
        Class::Image => {
            let dims: Vec<u8> = if op.name.contains("bvh") || op.name.contains("resinfo") {
                vec![0]
            } else {
                (0..8).collect()
            };
            for d in dims {
                if (op.name.starts_with("image_sample")
                    || op.name.starts_with("image_gather")
                    || op.name.contains("lod"))
                    && d >= 6
                {
                    continue;
                }
                let atomic = op.name.contains("atomic");
                v.push(Cfg::Img(ImgFields {
                    dmask: if atomic {
                        if op.name.contains("cmpswap") { 3 } else { 1 }
                    } else {
                        rng.below(16) as u8
                    },
                    dim: d,
                    a16: rng.bit() && !op.name.contains("bvh"),
                    d16: rng.bit()
                        && !atomic
                        && !op.name.contains("bvh")
                        && !op.name.contains("resinfo")
                        && !op.name.contains("get_lod"),
                    tfe: rng.below(4) == 0 && !atomic,
                    lwe: rng.below(4) == 0 && !atomic,
                    r128: rng.bit(),
                    glc: rng.bit(),
                    unorm: true,
                    ..Default::default()
                }));
            }
        }
        Class::Exp => {
            for _ in 0..4 {
                v.push(Cfg::Exp(ExpFields {
                    target: rng.below(64) as u8,
                    en: rng.below(16) as u8,
                    compr: rng.bit(),
                    done: rng.bit(),
                    vm: rng.bit(),
                }));
            }
        }
    }
    v
}

fn check(op: &'static str, cfg: &Cfg, lanes: u32, samples: u32, rng: &mut Rng) {
    rdna2_sem::bv::reset_terms();
    let sym = exec::<S>(op, cfg, lanes, &mut Sym);
    let refs: Vec<&S> = sym.iter().collect();
    // One signature per uninterpreted function (panics otherwise).
    let _ = rdna2_sem::smt::symbols(&refs);
    for _ in 0..samples {
        let mut c = Conc {
            rng,
            env: HashMap::new(),
        };
        let conc = exec::<C>(op, cfg, lanes, &mut c);
        assert_eq!(conc.len(), sym.len(), "{op} {cfg:?}: output count");
        for (i, (s, cv)) in sym.iter().zip(&conc).enumerate() {
            let e = rdna2_sem::smt::eval(s, &c.env);
            assert_eq!(e, *cv, "{op} {cfg:?} output {i}");
        }
    }
}

#[test]
fn symbolic_equals_concrete_mem() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let n: u32 = std::env::var("MEM_SAMPLES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(20);
    for op in mem::ops() {
        for cfg in configs(&op, &mut rng) {
            check(op.name, &cfg, 4, n, &mut rng);
        }
    }
}

#[test]
fn symbolic_equals_concrete_mem_wave32() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    for name in [
        "buffer_load_dword",
        "buffer_store_dwordx2",
        "buffer_atomic_add",
        "global_load_dword",
        "ds_write2_b32",
        "ds_add_rtn_u32",
        "exp",
    ] {
        let op = mem::find(name).unwrap();
        let cfg = configs(&op, &mut rng).remove(0);
        check(op.name, &cfg, 32, 3, &mut rng);
    }
}
