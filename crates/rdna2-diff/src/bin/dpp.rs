//! HOME-3029's DPP16 inactive-source case: translated, dumped and run.
use rdna2_diff::{enc, prog};

fn op(n: &str) -> u16 {
    enc::places()[n].op
}

pub fn program(ctrl: u16, bc: bool, fi: bool, exec: u32) -> Vec<u32> {
    let mut w = Vec::new();
    w.extend(enc::sop1(op("s_mov_b32"), 5, enc::ic(0)));
    w.extend(enc::s_load_dwordx4(8, 4));
    w.extend(enc::vop2(op("v_lshlrev_b32"), 20, enc::ic(2), 0));
    w.extend(enc::vop2(op("v_mul_u32_u24"), 1, enc::ic(3), 0));
    w.extend(enc::vop2(op("v_add_nc_u32"), 1, enc::ic(7), 1));
    w.extend(enc::vop1(op("v_mov_b32"), 2, 255));
    w.push(0xdead);
    w.extend(enc::vop1(op("v_mov_b32"), 31, enc::ic(0)));
    w.extend(enc::sop1(op("s_mov_b32"), 126, 255));
    w.push(exec);
    // v_add_nc_u32_dpp v2, v1, v31 ctrl bc fi, row_mask 0xf bank_mask 0xf
    w.push(u32::from(op("v_add_nc_u32")) << 25 | 2 << 17 | 31 << 9 | 0xFA);
    w.push(1 | u32::from(ctrl) << 8 | u32::from(fi) << 18 | u32::from(bc) << 19 | 0xF << 24 | 0xF << 28);
    w.extend(enc::sop1(op("s_mov_b32"), 126, 193));
    w.extend(enc::mubuf_offen(0x1C, 2, 20, 8, 0));
    w.push(enc::S_ENDPGM);
    w
}

fn main() {
    let code = program(0x112, false, false, 0xffff_fffd);
    for l in enc::check(&code[..code.len() - 1], false).unwrap() {
        println!("  {l}");
    }
    let t = larp_shader::emit::harness::translate(&prog::native_threads(&code, false, 32)).expect("translate");
    println!("{}", t.dump());
}
