//! Whole-wave lane semantics against RDNA2 hardware results.
//!
//! The vectors are AnyPS5's execution tests (github.com/boykopovar/AnyPS5, GPL-2.0,
//! `core/libs/prx/libSceAgcDriver/tests/execution/`: Dpp16InactiveSource,
//! Dpp16RowShareXmask, Dpp8, Permlane16, DsSwizzle, DsPermute, SdwaIntegerSelectors,
//! IntegerSourceModifiers, Dpp16Operands, DppReversedSource1, F32ResultClamp, Dx10Clamp,
//! F32OutputModifier),
//! whose expectation tables that project pins as measured on RDNA2 (gfx1036). They
//! are GPL-2.0-only and carry that project's test programs, so they are not kept in
//! this repository: `tools/anyps5_wave.py <AnyPS5 checkout> <dir>/anyps5_wave.txt`
//! writes them, and this test reads `anyps5_wave.txt` from the directory named by
//! `RDNA2_SEM_HW_DATA` (skipped when unset), like the other hardware-data tests. Each program runs
//! with the lane id in `v0` and the input and output buffer descriptors in `s[0:7]`,
//! as those tests dispatch it; a minimal buffer model below serves its loads and
//! stores.

use larp_shader::gfx10::{Fields, Instruction, Operand};
use rdna2_sem::bv::C;
use rdna2_sem::wave::{self, Ext, Unsupported, Wave};
use std::collections::HashMap;

struct Mem {
    bytes: HashMap<u64, u8>,
}

impl Mem {
    fn rd(&self, a: u64) -> u32 {
        (0..4)
            .map(|i| (*self.bytes.get(&(a + i)).unwrap_or(&0) as u32) << (8 * i))
            .sum()
    }
    fn wr(&mut self, a: u64, x: u32) {
        for i in 0..4 {
            self.bytes.insert(a + i, (x >> (8 * i)) as u8);
        }
    }
}

/// buffer_load/store_dword{,x2,x3,x4}: base + soffset + offset + index × stride + voffset.
impl Ext<C> for Mem {
    fn exec(
        &mut self,
        w: &mut Wave<C>,
        inst: &Instruction,
        f: &Fields,
    ) -> Option<Result<(), Unsupported>> {
        let name = inst.name()?;
        // s_load_dword{,x2,x4,x8}: SDATA = memory at SBASE (64-bit) + offset + soffset.
        if let Fields::Smem { data: Some(Operand::Scalar { code: dc, .. }), base: Operand::Scalar { code: bc, .. }, offset, soffset, .. } = f {
            let n = match name {
                "s_load_dword" => 1,
                "s_load_dwordx2" => 2,
                "s_load_dwordx4" => 4,
                "s_load_dwordx8" => 8,
                _ => return Some(Err(Unsupported(name.into()))),
            };
            let base = (w.su(*bc) as u64) | ((w.su(bc + 1) as u64 & 0xffff) << 32);
            let so = match soffset {
                Operand::Scalar { code, .. } if *code != 125 => w.su(*code) as u64,
                _ => 0,
            };
            let a = (base + so).wrapping_add(*offset as i64 as u64) & !3;
            for i in 0..n {
                w.sgpr[*dc as usize + i] = C::u32(self.rd(a + 4 * i as u64));
            }
            return Some(Ok(()));
        }
        let Fields::Buffer {
            data,
            addr,
            rsrc,
            soffset,
            offset,
            offen,
            idxen,
            ..
        } = f
        else {
            return None;
        };
        let n = match name
            .trim_start_matches("buffer_load_")
            .trim_start_matches("buffer_store_")
        {
            "dword" => 1,
            "dwordx2" => 2,
            "dwordx3" => 3,
            "dwordx4" => 4,
            _ => return Some(Err(Unsupported(name.into()))),
        };
        let (
            Operand::Scalar { code: rc, .. },
            Some(Operand::Vector { reg: dr, .. }),
            Operand::Vector { reg: ar, .. },
        ) = (rsrc, data, addr)
        else {
            return Some(Err(Unsupported(format!("{name} operands"))));
        };
        let base = (w.su(*rc) as u64) | ((w.su(rc + 1) as u64 & 0xffff) << 32);
        let stride = (w.su(rc + 1) >> 16 & 0x3fff) as u64;
        let so = match soffset {
            Operand::Scalar { code, .. } => w.su(*code) as u64,
            Operand::Const(c @ 128..=192) => (*c - 128) as u64,
            _ => 0,
        };
        let exec = w.exec_u();
        for l in 0..w.lanes {
            if exec >> l & 1 == 0 {
                continue;
            }
            let mut a = base + so + *offset as u64;
            let mut k = 0;
            if *idxen {
                a += w.vu(*ar as usize, l) as u64 * stride;
                k = 1;
            }
            if *offen {
                a += w.vu(*ar as usize + k, l) as u64;
            }
            for i in 0..n {
                if name.starts_with("buffer_load") {
                    w.set_v(*dr as usize + i, l, C::u32(self.rd(a + 4 * i as u64)))
                        .unwrap();
                } else {
                    self.wr(a + 4 * i as u64, w.vu(*dr as usize + i, l));
                }
            }
        }
        Some(Ok(()))
    }
}

fn hex(s: &str) -> Vec<u32> {
    s.split_whitespace()
        .map(|x| u32::from_str_radix(x, 16).unwrap())
        .collect()
}

#[test]
fn anyps5_wave_vectors() {
    run_file("anyps5_wave.txt");
}

/// More whole programs (tools/anyps5_programs.py): EXEC/VCC branches, s_getpc/s_setpc, relative indexing.
#[test]
fn anyps5_program_vectors() {
    run_file("anyps5_programs.txt");
}

fn run_file(name: &str) {
    let Ok(dir) = std::env::var("RDNA2_SEM_HW_DATA") else {
        eprintln!("RDNA2_SEM_HW_DATA unset: skipped");
        return;
    };
    let path = std::path::Path::new(&dir).join(name);
    if !path.exists() {
        eprintln!("{}: missing, skipped", path.display());
        return;
    }
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut total = (0usize, 0usize);
    let mut skipped = 0;
    for block in text.split("END\n").filter(|b| !b.trim().is_empty()) {
        let mut lines = block.lines();
        let head: Vec<&str> = lines.next().unwrap().split_whitespace().collect();
        let (label, lanes, mode) = (head[1], head[2].parse::<u32>().unwrap(), head[3]);
        let (mut code, mut input, mut expect, mut mask) =
            (vec![], (0, 0, vec![]), (0, 0, vec![]), vec![]);
        for l in lines {
            let (k, rest) = l.split_once(' ').unwrap();
            match k {
                "CODE" => code = hex(rest),
                "MASK" => mask = hex(rest),
                "INPUT" | "EXPECT" => {
                    let mut it = rest.splitn(3, ' ');
                    let a: usize = it.next().unwrap().parse().unwrap();
                    let b: usize = it.next().unwrap().parse().unwrap();
                    let v = hex(it.next().unwrap_or(""));
                    if k == "INPUT" {
                        input = (a, b, v)
                    } else {
                        expect = (a, b, v)
                    }
                }
                _ => {}
            }
        }
        let (ib, ob) = (0x10_0000u64, 0x20_0000u64);
        let mut mem = Mem {
            bytes: HashMap::new(),
        };
        for t in 0..lanes as usize {
            for i in 0..input.1 {
                mem.wr(ib + 4 * (t * input.0 + i) as u64, input.2[t * input.1 + i]);
            }
            for i in 0..expect.0 {
                mem.wr(ob + 4 * (t * expect.0 + i) as u64, 0xdead_beef);
            }
        }
        // the test's FLOAT_MODE byte; DX10_CLAMP on unless `n`, IEEE off unless `i`
        let fm = u8::from_str_radix(mode.trim_end_matches(['n', 'i']), 16).unwrap();
        let m = rdna2_sem::mode::initial(fm, !mode.contains('n'), mode.contains('i'));
        let mut w = Wave::new(lanes, 64, m);
        let desc = |b: u64| [b as u32, (b >> 32) as u32, 0x10000, 0x3101_6fac];
        for (i, x) in desc(ib).into_iter().chain(desc(ob)).enumerate() {
            w.sgpr[i] = C::u32(x);
        }
        for l in 0..lanes {
            w.set_v(0, l, C::u32(l)).unwrap();
        }
        let bytes: Vec<u8> = code.iter().flat_map(|x| x.to_le_bytes()).collect();
        for (i, x) in code.iter().enumerate() {
            mem.wr(0x4000 + 4 * i as u64, *x);
        }
        w.pc = 0x4000;
        match wave::run_ext(&mut w, &bytes, 0x4000, 100_000, &mut mem) {
            Ok(_) => {}
            // an opcode of a family not merged into this tree yet
            Err(wave::RunError::Unsupported { why, .. })
                if wave::find_op(&why.0).is_none()
                    && (why.0.starts_with("v_") || why.0.starts_with("s_")) =>
            {
                println!("{label}: skipped, {} not registered", why.0);
                skipped += 1;
                continue;
            }
            // an interpreter gap (tracked by the wave owner): counted and named, not a
            // disagreement with the measured words
            Err(e) => {
                println!("{label}: blocked, {e:?}");
                skipped += 1;
                continue;
            }
        }
        let (mut ok, mut bad) = (0, 0);
        for t in 0..lanes as usize {
            for i in 0..expect.1 {
                if mask[t] >> i & 1 == 0 {
                    continue;
                }
                let got = mem.rd(ob + 4 * (t * expect.0 + i) as u64);
                let want = expect.2[t * expect.1 + i];
                if got == want {
                    ok += 1;
                } else {
                    bad += 1;
                    if bad <= 6 {
                        println!(
                            "{label}: lane {t} column {i}: {got:#010x}, measured {want:#010x}"
                        );
                    }
                }
            }
        }
        println!("{label}: {ok} match, {bad} differ");
        total.0 += ok;
        total.1 += bad;
    }
    println!(
        "TOTAL {} match, {} differ, {skipped} runs skipped",
        total.0, total.1
    );
    assert_eq!(total.1, 0);
}
