//! HOME-3029's DPP16 inactive-source case (and the corpus's DPP16 controls):
//! `v_add_nc_u32_dpp v2, v1, v31` with lane 1 off in EXEC, through larp and
//! rdna2-sem's wave interpreter.
use larp_shader::emit::harness::HostModel;
use rdna2_diff::{enc, prog, run};

fn op(n: &str) -> u16 {
    enc::places()[n].op
}

pub fn program(ctrl: u16, bc: bool, fi: bool, exec: u32) -> Vec<u32> {
    let mut w = Vec::new();
    w.extend(enc::sop1(op("s_mov_b32"), 5, enc::ic(0)));
    w.extend(enc::s_load_dwordx4(8, 4));
    w.extend(enc::vop2(op("v_lshlrev_b32"), 20, enc::ic(6), 0));
    w.extend(enc::vop2(op("v_mul_u32_u24"), 1, enc::ic(3), 0));
    w.extend(enc::vop2(op("v_add_nc_u32"), 1, enc::ic(7), 1));
    w.extend(enc::vop1(op("v_mov_b32"), 2, 255));
    w.push(0xdead);
    w.extend(enc::vop1(op("v_mov_b32"), 31, enc::ic(0)));
    w.extend(enc::sop1(op("s_mov_b32"), 126, 255));
    w.push(exec);
    w.push(u32::from(op("v_add_nc_u32")) << 25 | 2 << 17 | 31 << 9 | 0xFA);
    w.push(1 | u32::from(ctrl) << 8 | u32::from(fi) << 18 | u32::from(bc) << 19 | 0xF << 24 | 0xF << 28);
    w.extend(enc::sop1(op("s_mov_b32"), 126, 193));
    w.extend(enc::mubuf_offen(0x1C, 2, 20, 8, 32));
    w.extend(enc::sop1(op("s_mov_b32"), 12, 255));
    w.push(prog::MARKER);
    w.extend(enc::vop1(op("v_mov_b32"), 11, enc::s(12)));
    w.extend(enc::mubuf_offen(0x1C, 11, 20, 8, 44));
    w.push(enc::S_ENDPGM);
    w
}

/// DPP8 (`sel`: eight 3-bit lane selects) of the same program.
pub fn program8(sel: u32, fi: bool, exec: u32) -> Vec<u32> {
    let mut w = program(0x112, false, false, exec);
    let at = w.iter().position(|&x| x & 0xFF == 0xFA && x >> 25 == u32::from(op("v_add_nc_u32"))).expect("dpp word");
    w[at] = (w[at] & !0xFF) | if fi { 0xEA } else { 0xE9 };
    w[at + 1] = 1 | sel << 8;
    w
}

fn main() {
    let strict = std::env::args().any(|a| a == "--strict");
    let mut differ = 0usize;
    let host = run::NV_GUESS;
    for sel in [0o01234567u32, 0o76543210, 0o00000000, 0o35172604] {
        for fi in [false, true] {
            for exec in [0xffff_fffdu32, 0xffff_ffff, 0x5555_5555, 0xffff_00f0] {
                let code = program8(sel, fi, exec);
                let init = vec![[0u32; prog::RECORD_DWORDS]; 32];
                match run::run_both(&code, false, &init, &host) {
                    Ok((got, want)) => {
                        let n = (0..32).filter(|&l| got[l][8] != want[l][8] || got[l][11] != want[l][11]).count();
                        differ += usize::from(n > 0);
                        println!("dpp8 sel={sel:o} fi={} exec={exec:#010x}: {}", u8::from(fi), if n == 0 { "MATCH".to_string() } else { format!("{n} lanes differ") });
                    }
                    Err(e) => {
                        differ += 1;
                        println!("dpp8 sel={sel:o} fi={} exec={exec:#010x}: error {e}", u8::from(fi));
                    }
                }
            }
        }
    }
    main16(&mut differ);
    if strict && differ > 0 {
        eprintln!("{differ} cases differ");
        std::process::exit(1);
    }
}

fn main16(differ: &mut usize) {
    let host = run::NV_GUESS;
    let _: HostModel = host;
    for (ctrl, what) in [(0x112u16, "row_shr:2"), (0x114, "row_shr:4"), (0x118, "row_shr:8"), (0x111, "row_shr:1"), (0x140, "row_mirror"), (0x1b, "quad_perm:[3,2,1,0]"), (0x4e, "quad_perm:[2,3,0,1]"), (0xb1, "quad_perm:[1,0,3,2]")] {
        for (bc, fi) in [(false, false), (true, false), (true, true), (false, true)] {
            for exec in [0xffff_fffdu32, 0xffff_ffff, 0x5555_5555, 0xffff_00f0] {
                let code = program(ctrl, bc, fi, exec);
                let init = vec![[0u32; prog::RECORD_DWORDS]; 32];
                match run::run_both(&code, false, &init, &host) {
                    Ok((got, want)) => {
                        let diff: Vec<String> = (0..32usize)
                            .filter(|&l| got[l][8] != want[l][8] || got[l][11] != want[l][11])
                            .map(|l| format!("lane {l}: larp {:#x} ref {:#x}", got[l][8], want[l][8]))
                            .collect();
                        *differ += usize::from(!diff.is_empty());
                        println!(
                            "{what} bc={} fi={} exec={exec:#010x}: {}{}",
                            u8::from(bc),
                            u8::from(fi),
                            if diff.is_empty() { "MATCH".to_string() } else { format!("{} lanes differ: ", diff.len()) },
                            diff.iter().take(6).cloned().collect::<Vec<_>>().join("; ")
                        );
                    }
                    Err(e) => {
                        *differ += 1;
                        println!("{what} bc={} fi={} exec={exec:#010x}: error {e}", u8::from(bc), u8::from(fi))
                    }
                }
            }
        }
    }
}
