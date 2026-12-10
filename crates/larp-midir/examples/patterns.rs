//! patterns <corpus> <hash-prefix>...: the commonest one-level operation
//! shapes (an operation and what makes its operands) after today's clean-up.
use std::collections::HashMap;
use larp_midir::bridge::{self, Bridge, Hook, OpDef, Val};

struct P(std::rc::Rc<std::cell::RefCell<HashMap<String, usize>>>);
fn kind(s: &larp_midir::bridge::Snapshot, v: Val) -> String {
    match v {
        Val::Inst(i) => {
            let t = larp_midir::dump::inst(s, i);
            let body = t.split(" = ").nth(1).unwrap_or("");
            let mut k: String = body.split(['(', ' ']).next().unwrap_or("").to_string();
            if let OpDef::Call(_, a) = &s.insts[i as usize].op { k = format!("{k}#{}", larp_midir::dump::val(s, a[0])); }
            if let OpDef::Cmp(p, ..) = &s.insts[i as usize].op { k = format!("cmp{p}"); }
            k
        }
        Val::Const(_) => format!("k{}", larp_midir::dump::val(s, v)),
        _ => "x".into(),
    }
}
impl Hook for P {
    fn before_clean_up(&mut self, _b: &mut Bridge<'_>) {}
    fn after_clean_up(&mut self, b: &mut Bridge<'_>) {
        let s = b.snapshot();
        let mut uses = vec![0usize; s.insts.len()];
        for bl in s.blocks.iter().filter(|b| b.term.is_some()) {
            for &i in &bl.body {
                let t = larp_midir::dump::inst(&s, i);
                for w in t.split(['%', ',', ')', ' ', '(']).skip(1) { let _ = w; }
                let ops: Vec<Val> = match &s.insts[i as usize].op {
                    OpDef::Bin(_, a, b) | OpDef::Cmp(_, a, b) => vec![*a, *b],
                    OpDef::Select(c, a, b) => vec![*c, *a, *b],
                    OpDef::Cast(_, a) | OpDef::Extract(a, _) => vec![*a],
                    OpDef::Call(_, a) => a[1..].to_vec(),
                    _ => vec![],
                };
                for o in ops { if let Val::Inst(x) = o { uses[x as usize] += 1; } }
            }
        }
        let mut m = self.0.borrow_mut();
        for bl in s.blocks.iter().filter(|b| b.term.is_some()) {
            for &i in &bl.body {
                let ops: Vec<Val> = match &s.insts[i as usize].op {
                    OpDef::Bin(_, a, b) | OpDef::Cmp(_, a, b) => vec![*a, *b],
                    OpDef::Select(c, a, b) => vec![*c, *a, *b],
                    OpDef::Cast(_, a) => vec![*a],
                    _ => continue,
                };
                if std::env::var_os("DEEP").is_some() {
                    if let OpDef::Cmp(1, Val::Inst(x), _) = s.insts[i as usize].op {
                        let sub: Vec<Val> = match &s.insts[x as usize].op {
                            OpDef::Select(_, a, b) => vec![*a, *b],
                            OpDef::Phi(a) => a.iter().map(|p| p.0).collect(),
                            OpDef::Bin(_, a, b) => vec![*a, *b],
                            OpDef::Call(_, a) => a[1..].to_vec(),
                            _ => vec![],
                        };
                        let k = format!("cmp1({}[{}])", kind(&s, Val::Inst(x)), sub.iter().map(|&o| { let k = kind(&s, o); if k.starts_with('k') && k.len() > 12 { "kF".to_string() } else { k } }).collect::<Vec<_>>().join(","));
                        *m.entry(k).or_default() += 1;
                    }
                    continue;
                }
                let k = format!("{}({})", kind(&s, Val::Inst(i)), ops.iter().map(|&o| {
                    let mut k = kind(&s, o);
                    if let Val::Inst(x) = o { if uses[x as usize] == 1 { k.push('¹'); } }
                    if k.starts_with('k') && k.len() > 12 { k = "kF".into(); }
                    k
                }).collect::<Vec<_>>().join(","));
                *m.entry(k).or_default() += 1;
            }
        }
    }
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    larp_shader::emit::set_host_max_wave(32);
    larp_shader::emit::set_host_nvidia(true);
    larp_shader::emit::set_host_hw_f16_rtz(true);
    larp_shader::emit::set_host_native16(true);
    let bytes = std::fs::read(&a[1]).unwrap();
    let st = std::rc::Rc::new(std::cell::RefCell::new(HashMap::new()));
    let mut hook: Box<dyn Hook> = Box::new(P(st.clone()));
    let mut o = 8;
    let mut seen = std::collections::HashSet::new();
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        let raw = &bytes[o..o + n];
        o += n;
        let h = format!("{:016x}", u64::from_be_bytes(blake3::hash(raw).as_bytes()[..8].try_into().unwrap()));
        if !a[2..].iter().any(|p| h.starts_with(p.as_str())) || !seen.insert(h) { continue; }
        let (_r, back) = bridge::with_hook(hook, || larp_shader::emit::translate(raw));
        hook = back;
    }
    let mut v: Vec<_> = st.borrow().clone().into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1));
    for (k, c) in v.iter().take(70) { println!("{c:6} {k}"); }
}
