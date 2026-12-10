//! fuzz-reduce <profile|-> <seed> [want]
//!
//! Generates the program of `seed` (FUZZ_STAGE, FUZZ_MAX_SIZE as in
//! fuzz-gen) and shrinks it while larp's verdict keeps the same key (or
//! `want`, a substring of the key): each vector, memory or export
//! instruction (not lane masks or lane reads) is replaced by `s_nop`s of the
//! same length, so offsets and branches stay put, and the replacement is
//! kept when the verdict is unchanged. Prints what remains (all scalar code
//! is kept): a small repro. Synthetic code only. FUZZ_REDUCE_OUT=<file>
//! writes the reduced program as a console container.
use larp_shader::gfx10;
use larp_shader_fuzz::check::translate_container;
use larp_shader_fuzz::profile::Profile;
use larp_shader_fuzz::synth::{Weights, compute, graphics, mesh};

const S_NOP: u32 = 0xbf80_0000;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let target = if a[1] == "-" { Profile::default() } else { Profile::from_text(&std::fs::read_to_string(&a[1]).expect("profile")) };
    let seed: u64 = a[2].parse().unwrap();
    larp_shader::emit::set_host_max_wave(32);
    let st = std::env::var("FUZZ_STAGE").unwrap_or_else(|_| "cs".into());
    let stage = match st.as_str() {
        "ps" => larp_shader::HwStage::Ps,
        "vs" => larp_shader::HwStage::Vs,
        "ms" => larp_shader::HwStage::Ms,
        _ => larp_shader::HwStage::Cs,
    };
    let w = Weights::from_profile(&target, &st);
    let g = match stage {
        larp_shader::HwStage::Cs => compute(&w, seed),
        larp_shader::HwStage::Ms => mesh(&w, seed),
        _ => graphics(&w, stage, seed),
    };
    let mut p = g.program;
    let key0 = translate_container(&p).1.key();
    let want = a.get(3).cloned().unwrap_or_else(|| key0.clone());
    if !key0.contains(&want) {
        println!("seed {seed}: verdict `{key0}` does not contain `{want}`");
        return;
    }
    let same = |p: &larp_shader::NativeProgram| translate_container(p).1.key().contains(&want);
    // Only vector, memory and export instructions are dropped. Scalar code
    // (control flow, EXEC and lane-mask bookkeeping, loop counters), lane
    // masks (`v_cmp*`) and lane reads stay, so the reduced program keeps the
    // original's regions and masks: dropping an EXEC save or a mask's
    // initial value would make a different program.
    let fixed = |i: &gfx10::Instruction| {
        use gfx10::Encoding as E;
        let n = i.name().unwrap_or("?");
        matches!(i.encoding, E::Sop1 | E::Sop2 | E::Sopc | E::Sopk | E::Sopp) || n.starts_with("v_cmp") || n.starts_with("v_readfirstlane") || n.starts_with("v_readlane") || n.starts_with("s_load") || n.starts_with("s_buffer_load")
    };
    let before = gfx10::decode(&p.code).unwrap().len();
    let mut tries = 0u64;
    loop {
        let mut changed = false;
        let insts = gfx10::decode(&p.code).unwrap();
        for i in insts.iter().rev() {
            if fixed(i) {
                continue;
            }
            let mut q = p.clone();
            for k in 0..i.words.len() {
                q.code[i.offset + 4 * k..i.offset + 4 * k + 4].copy_from_slice(&S_NOP.to_le_bytes());
            }
            tries += 1;
            if gfx10::decode(&q.code).is_ok() && same(&q) {
                p = q;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let insts = gfx10::decode(&p.code).unwrap();
    let left: Vec<_> = insts.iter().filter(|i| i.name() != Some("s_nop")).collect();
    let scalar = left.iter().filter(|i| fixed(i)).count();
    println!("seed {seed} ({st}, wave{}): `{want}`, {before} -> {} instructions, {scalar} of them kept scalar/mask code ({tries} tries)", if p.wave64 { 64 } else { 32 }, left.len());
    for i in left {
        println!("{:5x}: {}", i.offset, i.text(p.wave64));
    }
    let (bytes, verdict) = translate_container(&p);
    // FUZZ_REDUCE_OUT=<file>: the reduced program as a console container.
    if let Ok(path) = std::env::var("FUZZ_REDUCE_OUT") {
        std::fs::write(&path, &bytes).expect("write");
        println!("wrote {path} ({} bytes)", bytes.len());
    }
    println!("verdict: {}", match verdict {
        larp_shader_fuzz::check::Verdict::Refused(s, e) => format!("{s}: {e}"),
        v => v.key(),
    });
}
