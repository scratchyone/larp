//! loop_sink_ab <dir> <out>: for each `<hash>.<stage>.container` in `dir`, today's
//! translation (windy profile) without and with `LARP_OPT_LOOP_SINK`; the second goes to
//! `out/<hash>.<stage>.dxil` when it differs. Set `LARP_OPT_LOOP_SINK_CHECK=1` so every
//! program is checked by the CPU interpreter before and after (a difference keeps it).
fn title_end(views: u32) -> u32 {
    views - 2 - (1 << 17) - (1 << 18)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&a[1]);
    let out = std::path::PathBuf::from(&a[2]);
    std::fs::create_dir_all(&out).unwrap();
    {
        use larp_shader::emit::*;
        set_host_max_wave(32);
        set_host_hw_f16_rtz(true);
        set_host_native16(true);
        set_host_nvidia(true);
        set_view_heap_limit(1_000_000 - 1);
        set_view_title_limit(title_end(1_000_000));
    }
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter_map(|n| n.strip_suffix(".container").map(str::to_owned))
        .collect();
    names.sort();
    println!("program\tsunk\truns_same\tkept_original\tdxil_a\tdxil_b");
    for name in names {
        let c = std::fs::read(dir.join(format!("{name}.container"))).unwrap();
        let s0 = larp_shader::emit::loop_sink_stats();
        let a = larp_shader::emit::with_loop_sink(false, || larp_shader::emit::translate(&c));
        let b = larp_shader::emit::with_loop_sink(true, || larp_shader::emit::translate(&c));
        let s1 = larp_shader::emit::loop_sink_stats();
        let (Ok(a), Ok(b)) = (a, b) else {
            println!("{name}\tuntranslated");
            continue;
        };
        if a.dxil != b.dxil {
            std::fs::write(out.join(format!("{name}.dxil")), &b.dxil).unwrap();
        }
        println!("{name}\t{}\t{}\t{}\t{}\t{}", s1[0] - s0[0], s1[1] - s0[1], s1[2] - s0[2], a.dxil.len(), b.dxil.len());
    }
}
