//! Translates one synthetic program and prints its SP3 text and the module.
use rdna2_diff::{enc, prog};

fn main() {
    let name = std::env::args().nth(1).unwrap_or_else(|| "v_add_f32".into());
    let p = *enc::places().get(name.as_str()).expect("opcode");
    let body = match p.enc {
        larp_shader::gfx10::Encoding::Vop2 => enc::vop2(p.op, prog::DST, prog::vsrc(0), prog::SRC[1]),
        larp_shader::gfx10::Encoding::Vop1 => enc::vop1(p.op, prog::DST, prog::vsrc(0)),
        _ => enc::vop3(enc::e64_op(p).unwrap(), prog::DST, None, [prog::vsrc(0), prog::vsrc(1), prog::vsrc(2)], enc::Mods::default()),
    };
    let code = prog::program(&body, 1, false);
    for l in enc::check(&code, false).unwrap() {
        println!("  {l}");
    }
    match larp_shader::emit::harness::translate(&prog::native(&code, false)) {
        Ok(t) => println!("{}", t.dump()),
        Err(e) => println!("translate: {e}"),
    }
}
