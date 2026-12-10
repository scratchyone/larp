use larp_shader::gfx10::{self, Encoding};
use std::collections::BTreeMap;

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let data = std::fs::read(path).unwrap();
    let mut at = 8;
    println!("hash\tstage\twave64\tvgprs\ttotal\tsalu\tsmem\tvalu\tvmem\tds\texp\tmul_legacy\treadfirstlane\tsaveexec\tcndmask\tbranch\tbuf_load\timg\ts_load\tsched");
    let mut fails = 0;
    let mut names: BTreeMap<String, u64> = BTreeMap::new();
    while at + 4 <= data.len() {
        let n = u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        at += 4;
        let c = &data[at..at + n];
        at += n;
        let hash = &blake3::hash(c).to_hex()[..16];
        let Ok(cont) = larp_shader::Container::parse(c) else { fails += 1; continue };
        let Some(part) = cont.part(larp_shader::FourCC::DXIL) else { fails += 1; continue };
        let Ok(progs) = larp_shader::native::native_programs(part.data) else { fails += 1; continue };
        for p in progs {
            let Ok(insts) = gfx10::decode(&p.code) else { fails += 1; continue };
            let mut k = [0u64; 16];
            for i in &insts {
                let nm = i.name().unwrap_or("?");
                *names.entry(nm.to_string()).or_default() += 1;
                let sched = nm.starts_with("s_waitcnt") || nm == "s_nop" || nm.starts_with("s_inst_prefetch") || nm.starts_with("s_clause") || nm.starts_with("s_delay");
                if sched { k[7] += 1; continue; }
                k[0] += 1;
                match i.encoding {
                    Encoding::Sop2 | Encoding::Sopk | Encoding::Sop1 | Encoding::Sopc | Encoding::Sopp => k[1] += 1,
                    Encoding::Smem => k[2] += 1,
                    Encoding::Vop2 | Encoding::Vop1 | Encoding::Vopc | Encoding::Vop3 | Encoding::Vop3p | Encoding::Vintrp => k[3] += 1,
                    Encoding::Ds => k[5] += 1,
                    Encoding::Exp => k[6] += 1,
                    _ => k[4] += 1,
                }
                if nm.contains("legacy") { k[8] += 1; }
                if nm.starts_with("v_readfirstlane") { k[9] += 1; }
                if nm.contains("saveexec") { k[10] += 1; }
                if nm.starts_with("v_cndmask") { k[11] += 1; }
                if nm.starts_with("s_cbranch") || nm == "s_branch" { k[12] += 1; }
                if nm.starts_with("buffer_load") || nm.starts_with("tbuffer_load") || nm.starts_with("global_load") { k[13] += 1; }
                if nm.starts_with("image_") { k[14] += 1; }
                if nm.starts_with("s_load") || nm.starts_with("s_buffer_load") { k[15] += 1; }
            }
            let stage = format!("{:?}", p.stage);
            println!("{hash}\t{stage}\t{}\t{}\t{}", p.wave64 as u8, p.vgprs, k.iter().enumerate().filter(|(j, _)| *j != 7).map(|(_, v)| v.to_string()).collect::<Vec<_>>().join("\t").replacen("", "", 0) + &format!("\t{}", k[7]));
        }
    }
    eprintln!("fails {fails}");
    let mut v: Vec<_> = names.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1));
    for (n, c) in v.iter().take(60) { eprintln!("{c}\t{n}"); }
}
