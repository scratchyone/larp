//! lanesim: the legacy multiply fast lane (`LARP_OPT_LEGACY_LANE`) over the programs in larp's
//! created-shaders.bin, offline.
//!
//! lanesim <created-shaders.bin> <hashes.txt> <out.csv> [dxil-dir]
//!   For each program whose hash (first 16 hex digits of blake3 of its container) is listed:
//!   the reached code's counts and, when the lane pass ran, what it did (`emit::LaneCounts`).
//!   Run once without and once with `LARP_OPT_LEGACY_LANE=1`. With dxil-dir, each translation's
//!   container is written there as `<hash16>.dxil` (for the validator; keep it off any share).
use std::collections::HashSet;
use std::io::Write;

fn containers(bytes: &[u8]) -> Vec<&[u8]> {
    assert!(bytes.starts_with(b"VICPSHD1"));
    let (mut o, mut cs) = (8, Vec::new());
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        if o + n > bytes.len() {
            break;
        }
        cs.push(&bytes[o..o + n]);
        o += n;
    }
    cs
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).expect("corpus");
    let want: HashSet<String> = std::fs::read_to_string(&a[2])
        .expect("hashes")
        .lines()
        .map(|l| l.trim().to_owned())
        .filter(|l| !l.is_empty())
        .collect();
    let dir = a.get(4).cloned();
    larp_shader::emit::set_host_max_wave(32);
    larp_shader::emit::set_host_hw_f16_rtz(true);
    larp_shader::emit::set_host_native16(true);
    larp_shader::emit::set_view_heap_limit(999_999);
    larp_shader::emit::set_view_title_limit(606_783);
    let mut out = std::fs::File::create(&a[3]).unwrap();
    writeln!(
        out,
        "hash,stage,dxil_bytes,insts,blocks,peak,guards,laned,regions,factors,fast_before,fast_after,fast_before_alu,fast_after_alu,skip_const,skip_unprofitable,unmatched,total_before,total_after,fast_path,total_before_alu,total_after_alu,fast_path_alu,spec_seeds,guards_decided_t,guards_narrowed_t,guards_decided_all,guards_narrowed_all,error"
    )
    .unwrap();
    let mut seen = HashSet::new();
    for c in containers(&bytes) {
        let h = blake3::hash(c).to_hex()[..16].to_owned();
        if !want.contains(&h) || !seen.insert(h.clone()) {
            continue;
        }
        let _ = larp_shader::emit::spec::last_stats();
        let _ = larp_shader::emit::legacy_lane_counts();
        let r = std::panic::catch_unwind(|| larp_shader::emit::translate(c));
        match r {
            Ok(Ok(hs)) => {
                let (s, c) = larp_shader::emit::spec::last_stats().unwrap_or_default();
                let k = larp_shader::emit::legacy_lane_counts().unwrap_or_default();
                if let Some(d) = &dir {
                    std::fs::write(format!("{d}/{h}.dxil"), &hs.dxil).unwrap();
                }
                writeln!(
                    out,
                    "{h},{:?},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},",
                    hs.stage,
                    hs.dxil.len(),
                    s.insts,
                    s.blocks,
                    s.peak,
                    k.guards,
                    k.laned,
                    k.regions,
                    k.factors,
                    k.before,
                    k.after,
                    k.before_alu,
                    k.after_alu,
                    k.skip_const,
                    k.skip_unprofitable,
                    k.unmatched,
                    k.total_before,
                    k.total_after,
                    k.fast_path,
                    k.total_before_alu,
                    k.total_after_alu,
                    k.fast_path_alu,
                    c[0].seeds,
                    c[0].guards_decided,
                    c[0].guards_narrowed,
                    c[2].guards_decided,
                    c[2].guards_narrowed
                )
                .unwrap();
            }
            Ok(Err(e)) => {
                writeln!(
                    out,
                    "{h},,,,,,,,,,,,,,,,,,,,,,,,,,,,{}",
                    e.to_string().replace([',', '\n'], ";")
                )
                .unwrap();
            }
            Err(_) => writeln!(out, "{h},,,,,,,,,,,,,,,,,,,,,,,,,,,,panic").unwrap(),
        }
    }
}
