// SPDX-License-Identifier: GPL-3.0-or-later
use framec::{ir::Ir, report, synth, t1, tape, timing};
use std::path::PathBuf;
use std::time::Instant;

const USAGE: &str = "framec: whole-frame dataflow IR + analyses over larp frame tapes

usage:
  framec [analyze] <tape-dir> [--out DIR] [--costs key_us.csv | --cost-from <timed-tape-dir>] [--launch-us X]
         [--drain-us a,b,..] [--width a,b,..] [--fence-us X] [--graph-launch-us X] [--overhead-us a,b,..]
         [--l2-mb N] [--dram-gbs X] [--top N]
  framec gen <out-dir> [--frames N] [--draws N] [--dispatches N] [--unknown N] [--layers N] [--static-camera]
         [--dyn-obj-frac X] [--no-ts] [--no-oh] [--seed N] [--small]
  framec t1 <tape-dir> [--jitter-off <tape-dir>] [--lags 1-64|a,b,..] [--period N] [--out DIR] [--nodes]
         [--max-d N] [--dram-gbs X]

analyze prints the report and writes report.txt + CSVs to --out (default <tape-dir>/framec-out).
t1 writes the T1 memoization census (summary.md + CSVs) to --out (default <tape-dir>/t1).";

fn lags(v: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in v.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => {
                let (a, b): (usize, usize) = (
                    a.parse().map_err(|_| "bad --lags")?,
                    b.parse().map_err(|_| "bad --lags")?,
                );
                out.extend(a..=b);
            }
            None => out.push(part.parse().map_err(|_| "bad --lags")?),
        }
    }
    Ok(out)
}

fn run_t1(args: Vec<String>) -> Result<(), String> {
    let mut opts = t1::T1Opts {
        lags: (1..=64).collect(),
        ..Default::default()
    };
    let (mut pos, mut off, mut out, mut nodes) = (Vec::new(), None, None, false);
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--jitter-off" => off = Some(PathBuf::from(val()?)),
            "--lags" => opts.lags = lags(&val()?)?,
            "--period" => opts.period = Some(val()?.parse().map_err(|_| "bad --period")?),
            "--out" => out = Some(PathBuf::from(val()?)),
            "--max-d" => opts.max_d = val()?.parse().map_err(|_| "bad --max-d")?,
            "--dram-gbs" => opts.bandwidth_gbs = val()?.parse().map_err(|_| "bad --dram-gbs")?,
            "--nodes" => nodes = true,
            _ if a.starts_with("--") => return Err(format!("unknown option {a}")),
            _ => pos.push(a),
        }
    }
    let dir = PathBuf::from(pos.first().ok_or("t1 needs a tape directory")?);
    let t0 = Instant::now();
    let tape = tape::load_dir(&dir)?;
    if opts.period.is_none() {
        opts.period = t1::jitter_period(&tape);
    }
    let ir = Ir::build(&tape);
    let tm = timing::time(&ir, None);
    let main = t1::T1::run(&ir, &tm, opts.clone().with_meta(tape.meta.as_ref()));
    let off_parts = match &off {
        Some(d) => {
            let tp = tape::load_dir(d)?;
            let ir2 = Ir::build(&tp);
            let tm2 = timing::time(&ir2, None);
            Some((tp, ir2, tm2))
        }
        None => None,
    };
    let off_t1 = off_parts.as_ref().map(|(tp, ir2, tm2)| {
        t1::T1::run(
            ir2,
            tm2,
            t1::T1Opts {
                lags: vec![1],
                ..opts.clone()
            }
            .with_meta(tp.meta.as_ref()),
        )
    });
    let out = out.unwrap_or_else(|| dir.join("t1"));
    let md = t1::out::write_all(&main, off_t1.as_ref(), &out, nodes)?;
    println!("{md}");
    eprintln!(
        "framec t1: {:.2}s; wrote {}",
        t0.elapsed().as_secs_f64(),
        out.display()
    );
    Ok(())
}

fn list<T: std::str::FromStr>(v: &str) -> Result<Vec<T>, String> {
    v.split(',')
        .map(|x| x.trim().parse::<T>().map_err(|_| format!("bad value {x}")))
        .collect()
}

fn main() {
    if let Err(e) = run() {
        eprintln!("framec: {e}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), String> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{USAGE}");
        return Ok(());
    }
    if args[0] == "t1" {
        args.remove(0);
        return run_t1(args);
    }
    let cmd = match args[0].as_str() {
        "gen" | "analyze" => args.remove(0),
        _ => "analyze".to_string(),
    };
    let mut pos: Vec<String> = Vec::new();
    let mut it = args.into_iter();
    if cmd == "gen" {
        let mut p = synth::GenParams::default();
        while let Some(a) = it.next() {
            let mut val = || it.next().ok_or(format!("{a} needs a value"));
            match a.as_str() {
                "--small" => {
                    let frames = p.frames;
                    p = synth::GenParams {
                        frames,
                        ..synth::GenParams::small()
                    }
                }
                "--frames" => p.frames = val()?.parse().map_err(|_| "bad --frames")?,
                "--draws" => p.draws = val()?.parse().map_err(|_| "bad --draws")?,
                "--dispatches" => p.dispatches = val()?.parse().map_err(|_| "bad --dispatches")?,
                "--unknown" => p.unknown = val()?.parse().map_err(|_| "bad --unknown")?,
                "--layers" => p.layers = val()?.parse().map_err(|_| "bad --layers")?,
                "--dyn-obj-frac" => {
                    p.dyn_obj_frac = val()?.parse().map_err(|_| "bad --dyn-obj-frac")?
                }
                "--seed" => p.seed = val()?.parse().map_err(|_| "bad --seed")?,
                "--static-camera" => p.camera_moving = false,
                "--no-ts" => p.timestamps = false,
                "--no-oh" => p.oh = false,
                _ if a.starts_with("--") => return Err(format!("unknown option {a}")),
                _ => pos.push(a),
            }
        }
        let dir = PathBuf::from(pos.first().ok_or("gen needs an output directory")?);
        synth::generate(&dir, &p)?;
        println!("wrote {} frames to {}", p.frames, dir.display());
        return Ok(());
    }
    let mut o = report::Options {
        top: 10,
        ..Default::default()
    };
    while let Some(a) = it.next() {
        let mut val = || it.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--out" => o.out = Some(PathBuf::from(val()?)),
            "--costs" => o.costs = Some(PathBuf::from(val()?)),
            "--cost-from" => o.cost_from = Some(PathBuf::from(val()?)),
            "--launch-us" => o.launch_us = val()?.parse().map_err(|_| "bad --launch-us")?,
            "--drain-us" => o.sched.drain_us = list(&val()?)?,
            "--width" => o.sched.widths = list(&val()?)?,
            "--fence-us" => o.sched.fence_us = val()?.parse().map_err(|_| "bad --fence-us")?,
            "--graph-launch-us" => {
                o.sched.graph_launch_us = val()?.parse().map_err(|_| "bad --graph-launch-us")?
            }
            "--overhead-us" => o.sched.overhead_us = list(&val()?)?,
            "--l2-mb" => o.loc.l2_bytes = val()?.parse::<u64>().map_err(|_| "bad --l2-mb")? << 20,
            "--dram-gbs" => o.loc.dram_gbs = val()?.parse().map_err(|_| "bad --dram-gbs")?,
            "--top" => o.top = val()?.parse().map_err(|_| "bad --top")?,
            _ if a.starts_with("--") => return Err(format!("unknown option {a}")),
            _ => pos.push(a),
        }
    }
    let dir = PathBuf::from(pos.first().ok_or("need a tape directory")?);
    let t0 = Instant::now();
    let tape = tape::load_dir(&dir)?;
    let t_load = t0.elapsed();
    let ir = Ir::build(&tape);
    drop(tape);
    let t_ir = t0.elapsed();
    let out = o.out.clone().unwrap_or_else(|| dir.join("framec-out"));
    let a = report::analyze(ir, &o)?;
    let text = report::render(&a, &o, Some(&out))?;
    println!("{text}");
    eprintln!(
        "framec: load {:.2}s, IR {:.2}s, total {:.2}s; wrote {}",
        t_load.as_secs_f64(),
        (t_ir - t_load).as_secs_f64(),
        t0.elapsed().as_secs_f64(),
        out.display()
    );
    Ok(())
}
