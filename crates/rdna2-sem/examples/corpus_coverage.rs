//! corpus_coverage <created-shaders.bin> <out.csv>: runs every reachable instruction of
//! every console program in a corpus file through the interpreter (`wave::step_ext`
//! with `MemExt`, concrete reading, a fresh wave of zeros per instruction) and counts,
//! per opcode, how many are accepted and why the rest are not. Reads the user's own
//! corpus; writes only counts.
use larp_shader::gfx10;
use larp_shader::{Container, FourCC};
use rdna2_sem::bv::C;
use rdna2_sem::mem::{MemState, Policy};
use rdna2_sem::memext::MemExt;
use rdna2_sem::wave::{Ext, Unsupported, Wave, step_ext};
use larp_shader::gfx10::{Fields, Instruction};

/// Memory plus attribute data: every attribute channel's P0/P10/P20 is an
/// uninterpreted read of (index, chan, lane), so interpolation runs.
struct Full(MemExt<C>);
impl Ext<C> for Full {
    fn exec(&mut self, w: &mut Wave<C>, inst: &Instruction, f: &Fields) -> Option<Result<(), Unsupported>> {
        self.0.exec(w, inst, f)
    }
    fn attr(&mut self, _w: &Wave<C>, index: u8, chan: u8, l: u32) -> Option<[C; 3]> {
        use rdna2_sem::bv::Bv;
        let k = C::u32((index as u32) << 16 | (chan as u32) << 8 | l);
        Some([C::uf("attr_p0", &[k], 32), C::uf("attr_p10", &[k], 32), C::uf("attr_p20", &[k], 32)])
    }
}
use std::collections::BTreeMap;
use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).unwrap();
    assert!(bytes.starts_with(b"VICPSHD1"));
    let mut o = 8;
    let mut cs = Vec::new();
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        if o + n > bytes.len() {
            break;
        }
        cs.push(&bytes[o..o + n]);
        o += n;
    }
    // name -> (ok, unsupported reasons)
    let mut tab: BTreeMap<String, (u64, BTreeMap<String, u64>)> = BTreeMap::new();
    rdna2_sem::bv::set_uf_model(None);
    // Each distinct (wave size, instruction words) runs once; counts weigh by uses.
    let mut seen: std::collections::HashMap<(bool, Vec<u32>), Result<(), String>> = std::collections::HashMap::new();
    for c in &cs {
        let Ok(c) = Container::parse(c) else { continue };
        let Some(d) = c.part(FourCC::DXIL) else { continue };
        let Ok(ps) = larp_shader::native_programs(d.data) else { continue };
        for p in ps {
            let Ok(list) = gfx10::decode(&p.code) else { continue };
            let lanes = if p.wave64 { 64 } else { 32 };
            let nv = (p.vgprs as usize).max(256);
            let mut w: Option<Wave<C>> = None;
            for inst in &list {
                let name = inst.name().unwrap_or("?").to_string();
                let key = (p.wave64, inst.words.iter().copied().collect::<Vec<u32>>());
                if !seen.contains_key(&key) {
                    let w = w.get_or_insert_with(|| Wave::init(lanes, nv, |_, w| C::new(w, 0)));
                    // operands that index registers (M0) start at 0
                    w.sgpr[124] = C::u32(0);
                    w.pc = inst.offset as u64;
                    w.done = false;
                    let mut ext = Full(MemExt::new(MemState::new(65536, Policy::RDNA2)));
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| step_ext(w, inst, &mut ext)));
                    let v = match r {
                        Ok(Ok(_)) => Ok(()),
                        Ok(Err(u)) => Err(u.0.chars().take(80).collect()),
                        Err(p) => {
                            let m = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
                            Err(format!("panic: {}", m.chars().take(70).collect::<String>()))
                        }
                    };
                    seen.insert(key.clone(), v);
                }
                let e = tab.entry(name).or_default();
                match &seen[&key] {
                    Ok(()) => e.0 += 1,
                    Err(m) => *e.1.entry(m.clone()).or_default() += 1,
                }
            }
        }
    }
    let mut f = std::fs::File::create(&a[2]).unwrap();
    writeln!(f, "name,accepted,rejected,top_reason").unwrap();
    let (mut ok, mut bad) = (0u64, 0u64);
    for (n, (k, rs)) in &tab {
        let r: u64 = rs.values().sum();
        ok += k;
        bad += r;
        let top = rs.iter().max_by_key(|x| x.1).map(|x| x.0.replace([',', '\n'], ";")).unwrap_or_default();
        writeln!(f, "{n},{k},{r},{top}").unwrap();
    }
    eprintln!("accepted {ok}, rejected {bad}, opcodes {}", tab.len());
}
