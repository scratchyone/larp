use framec::{synth, ir::Ir, report, tape};
use std::path::PathBuf;
use std::time::Instant;

const USAGE: &str = "framec: whole-frame dataflow IR + analyses over larp frame tapes

usage:
  framec [analyze] <tape-dir> [--out DIR] [--costs key_us.csv | --cost-from <timed-tape-dir>] [--launch-us X]
         [--drain-us a,b,..] [--width a,b,..] [--fence-us X] [--graph-launch-us X] [--overhead-us a,b,..]
         [--l2-mb N] [--dram-gbs X] [--top N]
  framec gen <out-dir> [--frames N] [--draws N] [--dispatches N] [--unknown N] [--layers N] [--static-camera]
         [--dyn-obj-frac X] [--no-ts] [--no-oh] [--seed N] [--small]

analyze prints the report and writes report.txt + CSVs to --out (default <tape-dir>/framec-out).";

fn list<T: std::str::FromStr>(v: &str) -> Result<Vec<T>, String> {
    v.split(',').map(|x| x.trim().parse::<T>().map_err(|_| format!("bad value {x}"))).collect()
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
                    p = synth::GenParams { frames, ..synth::GenParams::small() }
                }
                "--frames" => p.frames = val()?.parse().map_err(|_| "bad --frames")?,
                "--draws" => p.draws = val()?.parse().map_err(|_| "bad --draws")?,
                "--dispatches" => p.dispatches = val()?.parse().map_err(|_| "bad --dispatches")?,
                "--unknown" => p.unknown = val()?.parse().map_err(|_| "bad --unknown")?,
                "--layers" => p.layers = val()?.parse().map_err(|_| "bad --layers")?,
                "--dyn-obj-frac" => p.dyn_obj_frac = val()?.parse().map_err(|_| "bad --dyn-obj-frac")?,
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
    let mut o = report::Options { top: 10, ..Default::default() };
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
            "--graph-launch-us" => o.sched.graph_launch_us = val()?.parse().map_err(|_| "bad --graph-launch-us")?,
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
