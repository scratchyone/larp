//! HOME-3029's DPP16 inactive-source case (and the corpus's DPP16 controls):
//! `v_add_nc_u32_dpp v2, v1, v31` with lane 1 off in EXEC, through larp and
//! rdna2-sem's wave interpreter.
use larp_shader::emit::harness::HostModel;
use rdna2_diff::{enc, prog, run};

fn op(n: &str) -> u16 {
    enc::places()[n].op
}

pub fn program(ctrl: u16, bc: bool, fi: bool, exec: u32) -> Vec<u32> {
    program_with(ctrl, bc, fi, exec, 0, 0xF)
}

/// [`program`] with v31 = `v31` and DPP `row_mask`.
pub fn program_with(ctrl: u16, bc: bool, fi: bool, exec: u32, v31: u8, row_mask: u32) -> Vec<u32> {
    let mut w = Vec::new();
    w.extend(enc::sop1(op("s_mov_b32"), 5, enc::ic(0)));
    w.extend(enc::s_load_dwordx4(8, 4));
    w.extend(enc::vop2(op("v_lshlrev_b32"), 20, enc::ic(6), 0));
    w.extend(enc::vop2(op("v_mul_u32_u24"), 1, enc::ic(3), 0));
    w.extend(enc::vop2(op("v_add_nc_u32"), 1, enc::ic(7), 1));
    w.extend(enc::vop1(op("v_mov_b32"), 2, 255));
    w.push(0xdead);
    w.extend(enc::vop1(op("v_mov_b32"), 31, enc::ic(v31)));
    w.extend(enc::sop1(op("s_mov_b32"), 126, 255));
    w.push(exec);
    w.push(u32::from(op("v_add_nc_u32")) << 25 | 2 << 17 | 31 << 9 | 0xFA);
    w.push(1 | u32::from(ctrl) << 8 | u32::from(fi) << 18 | u32::from(bc) << 19 | 0xF << 24 | row_mask << 28);
    w.extend(enc::sop1(op("s_mov_b32"), 126, 193));
    w.extend(enc::mubuf_offen(0x1C, 2, 20, 8, 32));
    w.extend(enc::sop1(op("s_mov_b32"), 12, 255));
    w.push(prog::MARKER);
    w.extend(enc::vop1(op("v_mov_b32"), 11, enc::s(12)));
    w.extend(enc::mubuf_offen(0x1C, 11, 20, 8, 44));
    w.push(enc::S_ENDPGM);
    w
}

fn main() {
    let host = run::NV_GUESS;
    if std::env::args().nth(1).as_deref() == Some("rule") {
        // HOME-2995's questions: is a bound_ctrl=1 source read as 0 with the add still done
        // (v31 = 5 → 5), and what a row_mask-disabled row gets.
        for (bc, fi, rm) in [(true, false, 0xF), (false, false, 0xF), (true, false, 0xE), (false, false, 0xE), (true, true, 0xE)] {
            let code = program_with(0x112, bc, fi, 0xffff_fffd, 5, rm);
            let init = vec![[0u32; prog::RECORD_DWORDS]; 32];
            let (got, want) = run::run_both(&code, false, &init, &host).expect("run");
            let show = |r: &Vec<[u32; prog::RECORD_DWORDS]>| (0..6).map(|l| format!("{:#x}", r[l][8])).collect::<Vec<_>>().join(" ");
            println!("row_shr:2 bc={} fi={} row_mask={rm:#x} v31=5 exec=0xfffffffd lanes 0-5: ref [{}] larp [{}]", u8::from(bc), u8::from(fi), show(&want), show(&got));
        }
        return;
    }
    let _: HostModel = host;
    for (ctrl, what) in [(0x112u16, "row_shr:2"), (0x114, "row_shr:4"), (0x118, "row_shr:8"), (0x111, "row_shr:1"), (0x140, "row_mirror"), (0x1b, "quad_perm:[3,2,1,0]"), (0x4e, "quad_perm:[2,3,0,1]"), (0xb1, "quad_perm:[1,0,3,2]")] {
        for (bc, fi) in [(false, false), (true, false), (true, true), (false, true)] {
            for exec in [0xffff_fffdu32, 0xffff_ffff, 0x5555_5555, 0xffff_00f0] {
                let code = program(ctrl, bc, fi, exec);
                let init = vec![[0u32; prog::RECORD_DWORDS]; 32];
                match run::run_both(&code, false, &init, &host) {
                    Ok((got, want)) => {
                        let diff: Vec<String> = (0..32)
                            .filter(|&l| got[l][8] != want[l][8] || got[l][11] != want[l][11])
                            .map(|l| format!("lane {l}: larp {:#x} ref {:#x}", got[l][8], want[l][8]))
                            .collect();
                        println!(
                            "{what} bc={} fi={} exec={exec:#010x}: {}{}",
                            u8::from(bc),
                            u8::from(fi),
                            if diff.is_empty() { "MATCH".to_string() } else { format!("{} lanes differ: ", diff.len()) },
                            diff.iter().take(6).cloned().collect::<Vec<_>>().join("; ")
                        );
                    }
                    Err(e) => println!("{what} bc={} fi={} exec={exec:#010x}: error {e}", u8::from(bc), u8::from(fi)),
                }
            }
        }
    }
}
