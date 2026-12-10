//! `rdna2-diff [--random N] [--seed S] [--examples K] [op...]`: every registered
//! rdna2-sem op (or those named) in every generated form, through larp's
//! translation and the exact executor, against the concrete reading. Prints a
//! markdown table and the examples of every class but `Match`.

use rdna2_diff::run::{self, Class};

fn hex(x: Option<u64>) -> String {
    x.map_or("-".into(), |v| format!("{v:#x}"))
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (mut random, mut seed, mut keep) = (100_000u64, 1u64, 4usize);
    let mut reference = run::Reference::Lane;
    let mut shard = (0usize, 1usize);
    let mut edges = 50_000u64;
    let mut names = Vec::new();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--random" => random = args.next().and_then(|x| x.parse().ok()).expect("--random N"),
            "--seed" => seed = args.next().and_then(|x| x.parse().ok()).expect("--seed S"),
            "--wave" => reference = run::Reference::Wave,
            "--mode" => {
                let v = args.next().expect("--mode M");
                run::set_mode(u32::from_str_radix(v.trim_start_matches("0x"), 16).expect("hex MODE"));
            }
            "--edges" => edges = args.next().and_then(|x| x.parse().ok()).expect("--edges N"),
            "--shard" => {
                let v = args.next().expect("--shard k/n");
                let (k, n) = v.split_once('/').expect("k/n");
                shard = (k.parse().expect("k"), n.parse().expect("n"));
            }
            "--examples" => keep = args.next().and_then(|x| x.parse().ok()).expect("--examples K"),
            _ => names.push(a),
        }
    }
    let ops: Vec<_> = rdna2_sem::ops::all()
        .into_iter()
        .filter(|o| names.is_empty() || names.iter().any(|n| n == o.name))
        .enumerate()
        .filter(|(k, _)| k % shard.1 == shard.0)
        .map(|(_, o)| o)
        .collect();
    println!("| op | form | cases | match | host-defined | NaN payload | approx | unexplained | needs f32 FTZ | dx.ops | note |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|");
    let mut details = String::new();
    for op in &ops {
        let mut forms = run::forms(op);
        if reference == run::Reference::Wave {
            forms.extend(run::mod_forms(op));
        }
        if forms.is_empty() {
            println!("| {} | - | 0 | | | | | | | | {} |", op.name, run::body(op, run::Form { salu: false, e64: true, wave64: false, mods: Default::default(), exec: 0 }).err().unwrap_or_default());
            continue;
        }
        let cases = run::cases_capped(op, random, seed, edges);
        for f in forms {
            let t0 = std::time::Instant::now();
            let r = run::check_with(op, f, &cases, keep, reference);
            let c = |k: &dyn Fn(&Class) -> bool| r.counts.iter().filter(|(c, _)| k(c)).map(|(_, n)| n).sum::<u64>();
            println!(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {:?} | {}{} |",
                op.name,
                f.label(),
                r.cases,
                c(&|c| *c == Class::Match),
                c(&|c| matches!(c, Class::Host(_))),
                c(&|c| *c == Class::NanPayload),
                c(&|c| *c == Class::Approx),
                c(&|c| *c == Class::Unexplained),
                r.needs_ftz,
                r.dx_ops,
                r.error.clone().unwrap_or_default(),
                if r.undefined.is_empty() { String::new() } else { format!(" undefined: {:?}", r.undefined) },
            );
            eprintln!("{} {}: {:.1}s", op.name, f.label(), t0.elapsed().as_secs_f64());
            if !r.examples.is_empty() || r.counts.keys().any(|c| matches!(c, Class::Host(_))) {
                details += &format!("\n### {} {} ({})\n", op.name, f.label(), r.sp3.join("; "));
                for (c, n) in &r.counts {
                    if *c != Class::Match {
                        details += &format!("- {c:?}: {n}\n");
                    }
                }
                for e in &r.examples {
                    details += &format!(
                        "  - {:?} src {:x?}: want d {} sd {}, got d {} sd {}\n",
                        e.class, e.src, hex(e.want_d), hex(e.want_sd), hex(e.got_d), hex(e.got_sd)
                    );
                }
            }
        }
    }
    println!("{details}");
}
