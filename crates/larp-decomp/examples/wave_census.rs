//! wave_census <created-shaders.bin> <out.csv> [threads] [dxil-dir]
//!
//! For every console program in a larp `created-shaders.bin` (the user's own dump; nothing of
//! it is read beyond the containers): its stage, whether it is wave64, and for wave64 programs
//! the cross-lane class ([`larp_decomp::wave::Class`]), the wave32 verdict and the reason of a
//! refusal, the console's barrier count, and with `dxil-dir` today's translation (windy's
//! host settings, as examples/census.rs) written as `<i>.dxil` for barrier counting. Output is
//! counts only.
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_decomp::wave::{self, Info, Sink, Verdict};
use larp_shader::native::StageIo;
use larp_shader::{Container, FourCC, HwStage};

fn row(i: usize, c: &[u8], dir: Option<&str>) -> String {
    let Ok(cont) = Container::parse(c) else { return format!("{i},,,,,,,,,,,,not dxbc") };
    let Some(dxil) = cont.part(FourCC::DXIL) else { return format!("{i},,,,,,,,,,,,no dxil") };
    let Ok(progs) = larp_shader::native_programs(dxil.data) else { return format!("{i},,,,,,,,,,,,no program") };
    let Some(native) = progs.into_iter().find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms)) else {
        return format!("{i},,,,,,,,,,,,no stage");
    };
    let (group, lds, threads) = match &native.io {
        StageIo::Cs(cs) => (cs.threads.iter().product::<u32>(), cs.lds_bytes(), cs.threads),
        StageIo::Ms(ms) => (ms.threads, 0, [ms.threads, 1, 1]),
        _ => (0, 0, [1, 1, 1]),
    };
    let stage = format!("{:?}", native.stage);
    if !native.wave64 {
        return format!("{i},{stage},0,{group},{lds},,,,,,,,");
    }
    let only = std::env::var("WAVE_CENSUS_STAGE").ok();
    if let Some(d) = dir
        && only.as_deref().is_none_or(|o| o == stage)
        && let Ok(Ok(h)) = std::panic::catch_unwind(|| larp_shader::emit::translate(c))
    {
        let _ = std::fs::write(format!("{d}/{i:05}.dxil"), &h.dxil);
    }
    let Ok(p) = larp_shader::spill::build(&native) else { return format!("{i},{stage},1,{group},{lds},,,,,,,,ir") };
    let Ok(st) = larp_shader::structure::structure(&p) else { return format!("{i},{stage},1,{group},{lds},,,,,,,,structure") };
    let info = Info { group, lds_bytes: lds, threads };
    let prof = wave::profile(&p, &st, info);
    let verdict = wave::plan(&p, &st, info, &prof);
    let (why, sink) = match &verdict {
        Verdict::Refused(w, s) => (
            w.to_string(),
            match s {
                Some(Sink::Branch { .. }) => "branch",
                Some(Sink::Effect { atomic: Some(_), .. }) => "atomic",
                Some(Sink::Effect { .. }) => "effect",
                Some(Sink::Exec { .. }) => "exec",
                None => "",
            },
        ),
        _ => (String::new(), ""),
    };
    let obl = match &verdict {
        Verdict::Wave32(o) => o.len(),
        _ => 0,
    };
    let kinds: Vec<&str> = wave::classify::src::NAMES.iter().filter(|(k, _)| prof.source_kinds() & k != 0).map(|(_, n)| *n).collect();
    let seen: Vec<&str> = wave::classify::src::NAMES.iter().filter(|(k, _)| prof.observed() & k != 0).map(|(_, n)| *n).collect();
    format!(
        "{i},{stage},1,{group},{lds},{},{},{},{},{},{},{obl},{why}|{sink}|src={}|obs={}|fl={}|lds_private={}",
        prof.class().name(),
        verdict.name(),
        prof.barriers,
        prof.half_local,
        prof.wide,
        prof.atomics_ret,
        kinds.join("+"),
        seen.join("+"),
        prof.firstlane_from.join("+"),
        if lds > 0 { larp_decomp::wave::lds::why(&p, threads).err().unwrap_or_else(|| "private".into()) } else { String::new() },
    )
}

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
    larp_shader::emit::set_host_max_wave(32);
    larp_shader::emit::set_view_heap_limit(999_999);
    larp_shader::emit::set_view_title_limit(std::env::var("CENSUS_TITLE").ok().and_then(|v| v.parse().ok()).unwrap_or(606_782));
    let threads: usize = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(1);
    let dir = a.get(4).cloned();
    if let Some(d) = &dir {
        std::fs::create_dir_all(d).unwrap();
    }
    let next = AtomicUsize::new(0);
    let rows = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(c) = cs.get(i) else { break };
                    let r = std::panic::catch_unwind(|| row(i, c, dir.as_deref())).unwrap_or_else(|_| format!("{i},,,,,,,,,,,,panic"));
                    rows.lock().unwrap().push((i, r));
                }
            });
        }
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort();
    let mut f = std::fs::File::create(&a[2]).unwrap();
    writeln!(f, "i,stage,wave64,group,lds,class,verdict,barriers,half_local,wide,atomics_ret,obligations,note").unwrap();
    for (_, r) in rows {
        writeln!(f, "{r}").unwrap();
    }
}
