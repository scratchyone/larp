//! probe <corpus> <hash-prefix>...: the lane-form module's shape for each program.
use std::collections::BTreeMap;
use larp_midir::bridge::{self, Bridge, Hook, OpDef, TermDef};

struct P;
impl Hook for P {
    fn before_clean_up(&mut self, b: &mut Bridge<'_>) {
        let s = b.snapshot();
        let mut calls: BTreeMap<String, usize> = BTreeMap::new();
        let mut ops: BTreeMap<&str, usize> = BTreeMap::new();
        let mut n = 0;
        let mut phis = 0;
        let mut conds = 0;
        let mut live = 0;
        for bl in &s.blocks {
            if bl.term.is_none() { continue; }
            live += 1;
            phis += bl.phis.len();
            if matches!(bl.term, Some(TermDef::CondBr(..))) { conds += 1; }
            for &i in &bl.body {
                n += 1;
                let k = match &s.insts[i as usize].op {
                    OpDef::Call(f, a) => {
                        let mut name = s.funcs[*f as usize].name.clone();
                        if let Some(bridge::Val::Const(c)) = a.first() { if let bridge::ConstDef::Int(x) = s.consts[*c as usize].1 { name = format!("{name}#{x}"); } }
                        *calls.entry(name).or_default() += 1; "call" }
                    OpDef::Bin(c, ..) => match c {0=>"add",1=>"sub",2=>"mul",7=>"shl",8=>"lshr",9=>"ashr",10=>"and",11=>"or",12=>"xor",_=>"bin/other"},
                    OpDef::Cast(..) => "cast", OpDef::Cmp(..) => "cmp", OpDef::Select(..) => "select",
                    OpDef::Extract(..) => "extract", OpDef::Phi(..) => "phi?", OpDef::Gep(..) => "gep",
                    OpDef::Load(..) => "load", OpDef::Store(..) => "store", OpDef::AtomicRmw(..) => "atomic", OpDef::CmpXchg(..) => "cmpxchg",
                };
                *ops.entry(k).or_default() += 1;
            }
        }
        println!("  lane form: {live} blocks ({conds} cond), {n} insts, {phis} phis, peak {:?}", b.peak_live());
        println!("  ops {ops:?}");
        let mut c: Vec<_> = calls.into_iter().collect();
        c.sort_by(|a, b| b.1.cmp(&a.1));
        println!("  calls {c:?}");
    }
    fn after_clean_up(&mut self, b: &mut Bridge<'_>) {
        println!("  after clean-up: {} insts, peak {:?}", b.reached_insts(), b.peak_live());
        if let Ok(d) = std::env::var("DUMP") { std::fs::write(d, larp_midir::dump::module(&b.snapshot())).unwrap(); }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    larp_shader::emit::set_host_max_wave(32);
    larp_shader::emit::set_host_nvidia(true);
    larp_shader::emit::set_host_hw_f16_rtz(true);
    larp_shader::emit::set_host_native16(true);
    let bytes = std::fs::read(&a[1]).unwrap();
    let mut o = 8;
    let mut hook: Box<dyn Hook> = Box::new(P);
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        let raw = &bytes[o..o + n];
        o += n;
        let h = format!("{:016x}", u64::from_be_bytes(blake3::hash(raw).as_bytes()[..8].try_into().unwrap()));
        if !a[2..].iter().any(|p| h.starts_with(p.as_str())) { continue; }
        println!("{h}");
        let (r, back) = bridge::with_hook(hook, || larp_shader::emit::translate(raw));
        hook = back;
        match r { Ok(s) => println!("  dxil {} bytes", s.dxil.len()), Err(e) => println!("  ERR {e}") }
    }
}
