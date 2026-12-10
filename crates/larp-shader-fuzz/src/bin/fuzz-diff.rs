//! `fuzz-diff`: the differential harness's command line (see
//! `crates/larp-shader-fuzz/DIFF.md`).
//!
//! ```text
//! fuzz-diff translate <corpus> <out> [--wave 32|64] [--title-limit N] [--rev TEXT] [--jobs N]
//! fuzz-diff exec --corpus C --old A --new B --out DIR [--seeds N] [--dxil dxil.dll] [--oracle DIR] [--dump DIR] [--no-repeat] [--nan-equal] [--shard I/N] [--timeout S]   (Windows / Wine)
//! fuzz-diff report --corpus C --old A --new B --exec DIR [--dxc PATH] [--dxv PATH]
//! fuzz-diff world --corpus C --out DIR [--seeds N]
//! fuzz-diff views <container...>
//! fuzz-diff mkcs <code.bin> <out> [--threads N] [--wave64] [--vgprs N] [--lds BYTES]
//! ```

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use larp_shader_fuzz::diff::{self, demo, iface, oracle, world};

struct Args {
    pos: Vec<String>,
    opts: BTreeMap<String, String>,
    flags: Vec<String>,
}

fn args(v: &[String], flags: &[&str]) -> Args {
    let mut a = Args { pos: Vec::new(), opts: BTreeMap::new(), flags: Vec::new() };
    let mut i = 0;
    while i < v.len() {
        if let Some(k) = v[i].strip_prefix("--") {
            if flags.contains(&k) {
                a.flags.push(k.into());
            } else {
                a.opts.insert(k.into(), v.get(i + 1).cloned().unwrap_or_default());
                i += 1;
            }
        } else {
            a.pos.push(v[i].clone());
        }
        i += 1;
    }
    a
}

impl Args {
    fn get(&self, k: &str) -> Option<&str> {
        self.opts.get(k).map(String::as_str)
    }
    fn num(&self, k: &str, d: u64) -> u64 {
        self.get(k).and_then(|v| v.parse().ok()).unwrap_or(d)
    }
    fn path(&self, k: &str) -> PathBuf {
        PathBuf::from(self.get(k).unwrap_or_else(|| die(&format!("--{k} is required"))))
    }
}

fn die(m: &str) -> ! {
    eprintln!("fuzz-diff: {m}");
    std::process::exit(2)
}

/// Container files (`DXBC`) of a corpus directory, by name.
fn corpus(dir: &Path) -> Vec<(String, PathBuf)> {
    let mut v: Vec<(String, PathBuf)> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| die(&format!("{}: {e}", dir.display())))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && p.extension().is_none_or(|x| x != "meta"))
        .filter(|p| {
            let mut magic = [0u8; 4];
            std::fs::File::open(p).and_then(|mut f| std::io::Read::read_exact(&mut f, &mut magic)).is_ok() && &magic == b"DXBC"
        })
        .map(|p| (p.file_name().unwrap().to_string_lossy().into_owned(), p))
        .collect();
    v.sort();
    v
}

fn bounds(path: &Path) -> world::Bounds {
    std::fs::read_to_string(path.with_extension("meta"))
        .or_else(|_| std::fs::read_to_string(format!("{}.meta", path.display())))
        .map(|t| world::Bounds::from_meta(&t))
        .unwrap_or_default()
}

fn config(dir: &Path) -> BTreeMap<String, String> {
    std::fs::read_to_string(dir.join("config.txt"))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| l.split_once(' ').map(|(a, b)| (a.to_owned(), b.to_owned())))
        .collect()
}

fn translate(a: &Args) {
    let (src, out) = match a.pos.as_slice() {
        [s, o] => (PathBuf::from(s), PathBuf::from(o)),
        _ => die("translate <corpus> <out>"),
    };
    let wave = a.num("wave", 32) as u32;
    let title = a.num("title-limit", 1024) as u32;
    std::fs::create_dir_all(&out).unwrap_or_else(|e| die(&e.to_string()));
    std::fs::write(
        out.join("config.txt"),
        format!(
            "rev {}\nwave {wave}\ntitle_limit {title}\nheap_limit {}\n",
            a.get("rev").unwrap_or("unknown"),
            2 * title - 1
        ),
    )
    .unwrap();
    let files = corpus(&src);
    let jobs = a.num("jobs", std::thread::available_parallelism().map_or(1, |n| n.get() as u64)) as usize;
    let next = std::sync::atomic::AtomicUsize::new(0);
    let t0 = Instant::now();
    std::panic::set_hook(Box::new(|_| {}));
    std::thread::scope(|s| {
        for _ in 0..jobs.max(1) {
            s.spawn(|| {
                larp_shader::emit::set_host_max_wave(wave);
                larp_shader::emit::set_view_title_limit(title);
                larp_shader::emit::set_view_heap_limit(2 * title - 1);
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some((name, path)) = files.get(i) else { break };
                    let bytes = std::fs::read(path).unwrap_or_default();
                    let t = Instant::now();
                    let r = std::panic::catch_unwind(|| diff::side::translate(&bytes));
                    let ms = t.elapsed().as_secs_f64() * 1e3;
                    let status = match r {
                        Ok((Ok(s), note)) => {
                            std::fs::write(out.join(format!("{name}.dxil")), &s.dxil).unwrap();
                            std::fs::write(out.join(format!("{name}.iface")), iface::dump(&s)).unwrap();
                            format!("ok {ms:.2}{}{note}", if note.is_empty() { "" } else { " " })
                        }
                        Ok((Err(e), _)) => format!("err {} {ms:.2} {e}", diff::error_kind(&e)),
                        Err(p) => {
                            let m = p
                                .downcast_ref::<String>()
                                .cloned()
                                .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                                .unwrap_or_default();
                            format!("panic {ms:.2} {}", m.replace('\n', " "))
                        }
                    };
                    std::fs::write(out.join(format!("{name}.status")), status + "\n").unwrap();
                }
            });
        }
    });
    let _ = std::panic::take_hook();
    let secs = t0.elapsed().as_secs_f64();
    println!("translated {} programs in {secs:.2} s ({:.1}/s, {jobs} jobs)", files.len(), files.len() as f64 / secs);
}

fn status(dir: &Path, name: &str) -> String {
    std::fs::read_to_string(dir.join(format!("{name}.status"))).unwrap_or_else(|_| "missing".into()).trim().to_owned()
}

fn world_cmd(a: &Args) {
    let src = a.path("corpus");
    let out = a.path("out");
    let seeds = a.num("seeds", 4);
    for (name, path) in corpus(&src) {
        let Ok(p) = diff::program(&std::fs::read(&path).unwrap_or_default()) else { continue };
        for seed in 0..seeds {
            let w = world::world(&p, seed, &bounds(&path));
            oracle::write_world(&out.join(&name).join(format!("s{seed}")), &w).unwrap();
        }
    }
}

/// `views <container>`: each descriptor use the harness finds, and the view it makes.
fn views_cmd(a: &Args) {
    for f in &a.pos {
        let p = diff::program(&std::fs::read(f).unwrap_or_default()).unwrap_or_else(|e| die(&e));
        let (views, conflicts, uses) = world::view_uses(&p);
        println!("{f}:");
        for (slot, entry, name, view) in uses {
            println!("  param {slot} entry {entry} (byte {}): {name} -> {view:?}", entry * 32);
        }
        println!("  views: {views:?}\n  conflicts: {conflicts:?}");
    }
}

fn mkcs(a: &Args) {
    let (code, out) = match a.pos.as_slice() {
        [c, o] => (PathBuf::from(c), PathBuf::from(o)),
        _ => die("mkcs <code.bin> <out>"),
    };
    let code = std::fs::read(&code).unwrap_or_else(|e| die(&e.to_string()));
    let p = demo::cs_program(&code, a.num("threads", 64) as u32, a.flags.iter().any(|f| f == "wave64"), a.num("vgprs", 32) as u16, a.num("lds", 0) as u32);
    std::fs::write(out, demo::cs_container(&p)).unwrap();
}

/// DXIL instructions in a container, by `dxc -dumpbin`: lines of function bodies.
fn dxil_count(dxc: &Path, file: &Path) -> Option<usize> {
    let o = std::process::Command::new(dxc).arg("-dumpbin").arg(file).output().ok()?;
    if !o.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&o.stdout);
    let mut inside = false;
    let mut n = 0;
    for l in text.lines() {
        if l.starts_with("define ") {
            inside = true;
        } else if l.starts_with('}') {
            inside = false;
        } else if inside {
            let t = l.trim_start();
            if l.starts_with("  ") && !t.is_empty() && !t.starts_with(';') {
                n += 1;
            }
        }
    }
    Some(n)
}

fn report(a: &Args) {
    let src = a.path("corpus");
    let (old, new) = (a.path("old"), a.path("new"));
    let exec_dir = a.get("exec").map(PathBuf::from);
    let dxc = a.get("dxc").map(PathBuf::from);
    let dxv = a.get("dxv").map(PathBuf::from);
    let mut exec_rows: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut exec_header = Vec::new();
    if let Some(d) = &exec_dir
        && let Ok(t) = std::fs::read_to_string(d.join("exec.tsv"))
    {
        let mut lines = t.lines();
        exec_header = lines.next().unwrap_or_default().split('\t').map(String::from).collect();
        for l in lines {
            let f: Vec<String> = l.split('\t').map(String::from).collect();
            exec_rows.insert(f[0].clone(), f);
        }
    }
    let mut rows = vec!["program\told\tnew\told_ms\tnew_ms\tiface\told_dxil\tnew_dxil\tdxv_old\tdxv_new\t".to_owned() + &exec_header.iter().skip(1).cloned().collect::<Vec<_>>().join("\t")];
    let mut tally: BTreeMap<String, usize> = BTreeMap::new();
    let (mut sum_old, mut sum_new, mut both) = (0usize, 0usize, 0usize);
    for (name, _) in corpus(&src) {
        let (so, sn) = (status(&old, &name), status(&new, &name));
        let kind = |s: &str| s.split_whitespace().take(if s.starts_with("err") { 2 } else { 1 }).collect::<Vec<_>>().join(":");
        let ms = |s: &str| {
            let f: Vec<&str> = s.split_whitespace().collect();
            (if s.starts_with("err") { f.get(2) } else { f.get(1) }).map_or("", |v| v).to_owned()
        };
        let fi = |d: &Path| std::fs::read_to_string(d.join(format!("{name}.iface"))).ok();
        let iface_eq = match (fi(&old), fi(&new)) {
            (Some(x), Some(y)) => if iface::debug_part(&x) == iface::debug_part(&y) { "equal" } else { "DIFFERS" },
            _ => "-",
        };
        let count = |d: &Path| dxc.as_ref().and_then(|x| dxil_count(x, &d.join(format!("{name}.dxil"))));
        let (co, cn) = (count(&old), count(&new));
        let valid = |d: &Path| -> String {
            let f = d.join(format!("{name}.dxil"));
            match &dxv {
                Some(x) if f.exists() => match std::process::Command::new(x).arg(&f).output() {
                    Ok(o) if o.status.success() => "clean".into(),
                    Ok(o) => format!(
                        "FAIL:{}",
                        String::from_utf8_lossy(&o.stderr).lines().chain(String::from_utf8_lossy(&o.stdout).lines()).next().unwrap_or("").replace('\t', " ")
                    ),
                    Err(_) => "-".into(),
                },
                _ => "-".into(),
            }
        };
        let (vo, vn) = (valid(&old), valid(&new));
        *tally.entry(format!("dxv old {} / new {}", vo.split(':').next().unwrap(), vn.split(':').next().unwrap())).or_default() += 1;
        if let (Some(x), Some(y)) = (co, cn) {
            sum_old += x;
            sum_new += y;
            both += 1;
        }
        let ex = exec_rows.get(&name).map(|f| f[1..].join("\t")).unwrap_or_default();
        let verdict = exec_rows
            .get(&name)
            .and_then(|f| exec_header.iter().position(|h| h == "verdict").and_then(|i| f.get(i)))
            .cloned()
            .unwrap_or_else(|| "no-exec".into());
        *tally.entry(format!("translate {} -> {}", kind(&so), kind(&sn))).or_default() += 1;
        *tally.entry(format!("interface {iface_eq}")).or_default() += 1;
        *tally.entry(format!("execution {verdict}")).or_default() += 1;
        rows.push(format!(
            "{name}\t{}\t{}\t{}\t{}\t{iface_eq}\t{}\t{}\t{vo}\t{vn}\t{ex}",
            kind(&so),
            kind(&sn),
            ms(&so),
            ms(&sn),
            co.map_or("-".into(), |c| c.to_string()),
            cn.map_or("-".into(), |c| c.to_string()),
        ));
    }
    let out = exec_dir.clone().unwrap_or_else(|| new.clone());
    std::fs::write(out.join("report.tsv"), rows.join("\n") + "\n").unwrap();
    let mut md = format!(
        "# fuzz-diff report\n\nold: `{}` ({})\nnew: `{}` ({})\n\n| outcome | programs |\n|---|---|\n",
        old.display(),
        config(&old).get("rev").cloned().unwrap_or_default(),
        new.display(),
        config(&new).get("rev").cloned().unwrap_or_default()
    );
    for (k, v) in &tally {
        md.push_str(&format!("| {k} | {v} |\n"));
    }
    if both > 0 {
        md.push_str(&format!(
            "\nDXIL instructions over the {both} programs both translated: old {sum_old}, new {sum_new} ({:+.1}%)\n",
            (sum_new as f64 / sum_old.max(1) as f64 - 1.0) * 100.0
        ));
    }
    std::fs::write(out.join("summary.md"), &md).unwrap();
    print!("{md}");
}

#[cfg(all(windows, feature = "exec"))]
fn exec(a: &Args) {
    use larp_shader::emit::validator::Validator;
    let src = a.path("corpus");
    let (old, new) = (a.path("old"), a.path("new"));
    let out = a.path("out");
    let seeds = a.num("seeds", 4);
    let oracle_dir = a.get("oracle").map(PathBuf::from);
    let dump_dir = a.get("dump").map(PathBuf::from);
    let repeat = !a.flags.iter().any(|f| f == "no-repeat");
    // `--nan-equal`: two f32 NaNs (any payload, any sign) compare equal.
    let nan_equal = a.flags.iter().any(|f| f == "nan-equal");
    std::fs::create_dir_all(&out).unwrap();
    let (co, cn) = (config(&old), config(&new));
    let title: u32 = co.get("title_limit").and_then(|v| v.parse().ok()).unwrap_or(1024);
    if cn.get("title_limit") != co.get("title_limit") {
        die("the two translations were made under different view-title limits");
    }
    larp_shader::emit::set_view_title_limit(title);
    larp_shader::emit::set_view_heap_limit(2 * title - 1);
    let ex = diff::exec::Exec::new().unwrap_or_else(|e| die(&format!("no D3D12 device: {e}")));
    eprintln!("device: wave lanes {}..{}", ex.lanes[0], ex.lanes[1]);
    let mut validator = a.get("dxil").map(|p| Validator::load(Some(Path::new(p))).unwrap_or_else(|e| die(&e)));
    let header = "program\tdxv_old\tdxv_new\tpso_old\tpso_new\tseeds\tverdict\tdiff_words\tnon_nan_words\tfirst_diff\toracle_old\toracle_new\texec_ms\tpso_ms";
    let t0 = Instant::now();
    // `--shard i/n`: every n-th program from the i-th, for n processes side by side.
    let (shard, shards) = a
        .get("shard")
        .and_then(|v| v.split_once('/'))
        .and_then(|(i, n)| Some((i.parse::<usize>().ok()?, n.parse::<usize>().ok()?)))
        .unwrap_or((0, 1));
    let files: Vec<_> = corpus(&src).into_iter().enumerate().filter(|(i, _)| i % shards == shard).map(|(_, f)| f).collect();
    // Rows go out as they are made, so a run that a program crashes resumes after it
    // (`progress.<shard>` names the program in hand; the caller lists it in
    // `crashed.<shard>` and runs again).
    let tsv = out.join(if shards > 1 { format!("exec.{shard}.tsv") } else { "exec.tsv".into() });
    let done: std::collections::BTreeSet<String> = std::fs::read_to_string(&tsv)
        .unwrap_or_default()
        .lines()
        .skip(1)
        .filter_map(|l| l.split('\t').next().map(String::from))
        .collect();
    // `crashed.<shard>`: `<name>` (the process died on it) or `<name>\thang` (the watchdog stopped it).
    let crashed_file = out.join(format!("crashed.{shard}"));
    let crashed: BTreeMap<String, &str> = std::fs::read_to_string(&crashed_file)
        .unwrap_or_default()
        .lines()
        .map(|l| match l.split_once('\t') {
            Some((n, _)) => (n.to_owned(), "hang"),
            None => (l.to_owned(), "exec-crash"),
        })
        .collect();
    // `--timeout S` (default 120): a program still running after S seconds is a hang; the
    // watchdog records it and ends the process, and the caller resumes after it.
    let limit = a.num("timeout", 120);
    let current: std::sync::Arc<std::sync::Mutex<Option<(String, Instant)>>> = Default::default();
    {
        let current = current.clone();
        let (crashed_file, progress) = (crashed_file.clone(), out.join(format!("progress.{shard}")));
        std::thread::spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            if let Some((name, t)) = current.lock().unwrap().clone()
                && t.elapsed().as_secs() >= limit
            {
                let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&crashed_file).unwrap();
                std::io::Write::write_all(&mut f, format!("{name}\thang\n").as_bytes()).unwrap();
                let _ = std::fs::remove_file(&progress);
                eprintln!("watchdog: {name} ran past {limit} s");
                std::process::exit(3);
            }
        });
    }
    let mut sink = std::fs::OpenOptions::new().create(true).append(true).open(&tsv).unwrap();
    if done.is_empty() {
        std::io::Write::write_all(&mut sink, format!("{header}\n").as_bytes()).unwrap();
    }
    let progress = out.join(format!("progress.{shard}"));
    let mut rows: Vec<String> = Vec::new();
    let mut tally: BTreeMap<String, usize> = BTreeMap::new();
    for (name, path) in &files {
        for r in rows.drain(..) {
            std::io::Write::write_all(&mut sink, format!("{r}\n").as_bytes()).unwrap();
        }
        if done.contains(name) {
            continue;
        }
        if let Some(&why) = crashed.get(name) {
            *tally.entry(why.into()).or_default() += 1;
            let what = if why == "hang" { "ran past the watchdog's limit" } else { "the executor process died on it" };
            rows.push(format!("{name}\t-\t-\t-\t-\t0\t{why}\t0\t0\t{what}\t-\t-\t0\t0"));
            continue;
        }
        std::fs::write(&progress, name).unwrap();
        *current.lock().unwrap() = Some((name.clone(), Instant::now()));
        let t = Instant::now();
        let prog = match diff::program(&std::fs::read(path).unwrap_or_default()) {
            Ok(p) => p,
            Err(e) => {
                rows.push(format!("{name}\t-\t-\t-\t-\t0\tbad-container\t0\t0\t{e}\t-\t-\t0\t0"));
                continue;
            }
        };
        let b = bounds(path);
        let load = |d: &Path| -> Option<larp_shader::emit::HostShader> {
            if !status(d, name).starts_with("ok") {
                return None;
            }
            let dxil = std::fs::read(d.join(format!("{name}.dxil"))).ok()?;
            let text = std::fs::read_to_string(d.join(format!("{name}.iface"))).ok()?;
            iface::parse(&text, dxil).ok()
        };
        let (so, sn) = (load(&old), load(&new));
        let mut dxv = |s: &Option<larp_shader::emit::HostShader>| -> String {
            match (s, validator.as_mut()) {
                (None, _) => "-".into(),
                (Some(_), None) => "skipped".into(),
                (Some(s), Some(v)) => {
                    let mut c = s.dxil.clone();
                    match v.validate(&mut c) {
                        Ok(()) => "clean".into(),
                        Err(e) => format!("FAIL:{}", e.lines().next().unwrap_or("").replace('\t', " ")),
                    }
                }
            }
        };
        let (dxv_o, dxv_n) = (dxv(&so), dxv(&sn));
        let pso = |s: &Option<larp_shader::emit::HostShader>| s.as_ref().map(|s| ex.pipeline(s));
        let tp = Instant::now();
        let (po, pn) = (pso(&so), pso(&sn));
        let pso_ms = tp.elapsed().as_secs_f64() * 1e3;
        let ptxt = |p: &Option<Result<diff::exec::Pipeline, String>>| match p {
            None => "-".to_owned(),
            Some(Ok(_)) => "ok".into(),
            Some(Err(e)) => format!("FAIL:{}", e.replace(['\t', '\n'], " ")),
        };
        let mut verdict = "same".to_owned();
        let mut first = String::new();
        let mut words = 0usize;
        let mut real_words = 0usize;
        let mut ran = 0u64;
        let mut oracle_v = ["-".to_owned(), "-".to_owned()];
        match (&po, &pn, &so, &sn) {
            (Some(Ok(_)), Some(Ok(_)), Some(_), Some(_)) if !world::world(&prog, 0, &b).conflicts.is_empty() => {
                verdict = "view-conflict".into();
                first = format!("table entries taken as two different views: {:?}", world::world(&prog, 0, &b).conflicts);
            }
            (Some(Ok(po)), Some(Ok(pn)), Some(so), Some(sn)) => {
                for seed in 0..seeds {
                    let w = world::world(&prog, seed, &b);
                    let run = |s, p| world::plan(s, &w, title).and_then(|plan| ex.run(p, &plan));
                    let (ro, rn) = (run(so, po), run(sn, pn));
                    ran += 1;
                    // A program whose result depends on the order its threads run in
                    // (racing stores) differs from itself: no translation is to blame.
                    if repeat {
                        let mut unsteady = None;
                        if let (Ok(o), Ok(again)) = (&ro, run(so, po))
                            && let Some(d) = diff::first_difference_nan(o, &again, nan_equal)
                        {
                            unsteady = Some(("old", d));
                        } else if let (Ok(n), Ok(again)) = (&rn, run(sn, pn))
                            && let Some(d) = diff::first_difference_nan(n, &again, nan_equal)
                        {
                            unsteady = Some(("new", d));
                        }
                        if let Some((side, (k, at, x, y))) = unsteady {
                            verdict = "racy".into();
                            first = format!("seed{seed} {side} twice: {k}+{at:#x} {x:08x} vs {y:08x}");
                            break;
                        }
                    }
                    match (ro, rn) {
                        (Ok(o), Ok(n)) => {
                            if let Some(d) = &dump_dir {
                                let dd = d.join(name);
                                std::fs::create_dir_all(&dd).unwrap();
                                for (tag, r) in [("old", &o), ("new", &n)] {
                                    for (k, bytes) in r {
                                        std::fs::write(dd.join(format!("s{seed}.{k}.{tag}")), bytes).unwrap();
                                    }
                                }
                            }
                            if let Some(d) = &oracle_dir
                                && let Some(c) = oracle::read_outputs(&d.join(name).join(format!("s{seed}")), &w)
                            {
                                for (i, r) in [&o, &n].into_iter().enumerate() {
                                    // The fault list is the host's, not a console buffer.
                                    let r: Vec<_> = r.iter().filter(|(k, _)| *k != world::BufKey::Faults).cloned().collect();
                                    let same = diff::first_difference_nan(&c, &r, nan_equal).is_none();
                                    if oracle_v[i] != "DIFFERS" {
                                        oracle_v[i] = if same { "same" } else { "DIFFERS" }.into();
                                    }
                                }
                            }
                            if let Some((k, at, x, y)) = diff::first_difference_nan(&o, &n, nan_equal) {
                                if verdict == "same" {
                                    verdict = "DIFFERS".into();
                                    first = format!("seed{seed} {k}+{at:#x} old={x:08x} new={y:08x}");
                                    let dd = out.join("diffs").join(name);
                                    std::fs::create_dir_all(&dd).unwrap();
                                    for (tag, r) in [("old", &o), ("new", &n)] {
                                        for (k, bytes) in r {
                                            std::fs::write(dd.join(format!("s{seed}.{k}.{tag}")), bytes).unwrap();
                                        }
                                    }
                                }
                                words += diff::differing_words(&o, &n).0;
                                real_words += diff::differing_words(&o, &n).1;
                            }
                        }
                        (Err(e), _) => {
                            verdict = "run-error-old".into();
                            first = e.replace(['\t', '\n'], " ");
                            break;
                        }
                        (_, Err(e)) => {
                            verdict = "run-error-new".into();
                            first = e.replace(['\t', '\n'], " ");
                            break;
                        }
                    }
                }
            }
            _ => {
                verdict = match (&so, &sn) {
                    (None, None) => "both-untranslated",
                    (None, _) => "old-untranslated",
                    (_, None) => "new-untranslated",
                    _ => "pso-failed",
                }
                .into();
            }
        }
        *tally.entry(verdict.clone()).or_default() += 1;
        rows.push(format!(
            "{name}\t{dxv_o}\t{dxv_n}\t{}\t{}\t{ran}\t{verdict}\t{words}\t{real_words}\t{first}\t{}\t{}\t{:.1}\t{pso_ms:.1}",
            ptxt(&po),
            ptxt(&pn),
            oracle_v[0],
            oracle_v[1],
            t.elapsed().as_secs_f64() * 1e3
        ));
    }
    *current.lock().unwrap() = None;
    for r in rows.drain(..) {
        std::io::Write::write_all(&mut sink, format!("{r}\n").as_bytes()).unwrap();
    }
    let _ = std::fs::remove_file(&progress);
    let secs = t0.elapsed().as_secs_f64();
    println!(
        "executed {} programs x 2 translations x {seeds} seeds in {secs:.2} s ({:.2} programs/s)",
        files.len(),
        files.len() as f64 / secs
    );
    for (k, v) in tally {
        println!("  {k}: {v}");
    }
    let ph: Vec<String> = diff::exec::PHASES.iter().map(|p| format!("{:.0}", p.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6)).collect();
    eprintln!("run phases, cumulative ms at the end of buffers/views/record/execute/readback: {}", ph.join(" "));
}

#[cfg(not(all(windows, feature = "exec")))]
fn exec(_: &Args) {
    die("exec runs in the Windows build (--features exec, x86_64-pc-windows-gnu; on Linux under Wine)");
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = v.first() else { die("translate | exec | report | world | mkcs") };
    let a = args(&v[1..], &["wave64", "no-repeat", "nan-equal"]);
    match cmd.as_str() {
        "translate" => translate(&a),
        "exec" => exec(&a),
        "report" => report(&a),
        "world" => world_cmd(&a),
        "mkcs" => mkcs(&a),
        "views" => views_cmd(&a),
        _ => die("translate | exec | report | world | mkcs"),
    }
}
