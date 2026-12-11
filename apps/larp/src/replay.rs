//! `larp replay` and `larp replay-diff` (the frame-replay lab, HOME-3048 /
//! HOME-3059): play a capture of the title's frames with no title and no
//! visible window, and compare two plays (or a play and the capture's
//! own `golden/`) hash by hash, picture by picture and pass by pass.
//!
//! A/B is one `larp.exe` with two engines: `LARP_ENGINE_DLL=a.dll larp
//! replay <cap> --out A`, the same with `b.dll` and `--out B`, then `larp
//! replay-diff A B`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use larp_gpu::replay::{oracle, png, timing};

/// `[first, end)` from `a:b`, or one frame from `a`.
pub(crate) fn parse_frames(text: &str) -> Result<(u64, u64), String> {
    let bad = || format!("frames are `first:end` (end not played) or one frame, not {text:?}");
    let (a, b) = match text.split_once(':') {
        Some((a, b)) => {
            let a: u64 = a.trim().parse().map_err(|_| bad())?;
            let b: u64 = b.trim().parse().map_err(|_| bad())?;
            (a, b)
        }
        None => {
            let a: u64 = text.trim().parse().map_err(|_| bad())?;
            (a, a + 1)
        }
    };
    if a < b { Ok((a, b)) } else { Err(bad()) }
}

/// `larp replay <dir>`: the run's addresses were reserved at the process's
/// start (`larp_gpu::replay::ranges::reserve_from_command_line`); plays
/// the capture headless into `out`. The player plays from the device's
/// creation (HOME-3048's v0, no trim yet), so each repeat is a process of
/// its own: this one plays the first, and runs itself again for the rest
/// (`--repeat-index`), each into `out/repeat-<k>`, whose timing is added
/// to `out/timing.csv`.
pub(crate) fn run(
    dir: &Path,
    frames: Option<(u64, u64)>,
    repeat: u32,
    out: Option<PathBuf>,
    repeat_index: u32,
) -> Result<i32> {
    use larp_gpu::replay::ranges;
    anyhow::ensure!(
        dir.is_dir(),
        "replay: {} is not a capture folder",
        dir.display()
    );
    let ranges_file = dir.join("ranges.tsv");
    match ranges::early() {
        Some(Ok(n)) => tracing::info!(blocks = n, "replay: the run's addresses are held"),
        Some(Err(ranges::Failure::Read { error: 2 | 3 })) => {
            tracing::warn!(path = %ranges_file.display(), "replay: no ranges.tsv; no address of the run is held")
        }
        Some(Err(f @ ranges::Failure::Collisions { .. })) => {
            // Something of this process (its address layout is random) sat
            // where a block of the run goes: a new process lays out anew.
            let tries: u32 = std::env::var("LARP_REPLAY_RESPAWN")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            if tries >= 8 {
                bail!(ranges::failure_text(&f, &ranges_file));
            }
            tracing::warn!(tries, why = %ranges::failure_text(&f, &ranges_file), "replay: the run's addresses are taken in this process; starting another");
            let mut args = std::env::args_os();
            let exe = std::env::current_exe()?;
            args.next();
            let status = std::process::Command::new(exe)
                .args(args)
                .env("LARP_REPLAY_RESPAWN", (tries + 1).to_string())
                .status()?;
            return Ok(status.code().unwrap_or(1));
        }
        Some(Err(f)) => bail!(ranges::failure_text(&f, &ranges_file)),
        None => bail!(
            "replay: the run's addresses were not reserved at the start (the command line was not recognised as `larp replay <dir>`)"
        ),
    }
    let out = out.unwrap_or_else(|| dir.join("out"));
    std::fs::create_dir_all(&out).with_context(|| format!("making {}", out.display()))?;
    if repeat_index == 0 {
        std::fs::write(out.join("run.txt"), run_text(dir, frames, repeat))?;
    }
    match larp_gpu::replay::play::apply_run_settings(dir) {
        Ok(applied) => tracing::info!(switches = applied.join(" "), "replay: the run's settings"),
        Err(e) => {
            tracing::warn!(%e, "replay: the run's settings could not be read; this process's own hold")
        }
    }
    prepare()?;
    larp_gpu::replay::bench::start(&out, frames, repeat_index)?;
    larp_gpu::replay::probe::start(&out)?;
    // `LARP_REPLAY_VERIFY=1`: the seed against the capture's card.pack, and
    // each frame against its golden oracle (`verify.tsv`).
    if repeat_index == 0 && std::env::var_os("LARP_REPLAY_VERIFY").is_some_and(|v| v == "1") {
        larp_gpu::replay::verify::start(&out, dir)?;
    }
    let options = larp_gpu::replay::play::Options {
        // `--frames a:b`, else `LARP_REPLAY_FRAMES=<n>`: stop after frame n.
        last_frame: frames.map_or_else(
            || {
                std::env::var("LARP_REPLAY_FRAMES")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0)
            },
            |(_, end)| end,
        ),
        trim: std::env::var_os("LARP_REPLAY_TRIM").is_some_and(|v| v == "1"),
        window: std::env::var("LARP_REPLAY_WINDOW_INDEX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0),
        // `LARP_REPLAY_LOOPS=<n>` with `--frames a:b`: frames a..b played
        // n more times in this process (timing mode's tight loop).
        loops: std::env::var("LARP_REPLAY_LOOPS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0),
        first: frames.map_or(0, |(first, _)| first),
    };
    tracing::info!(
        mode = ?larp_gpu::replay::bench::mode(),
        shots = ?larp_gpu::replay::bench::shots(),
        loops = options.loops,
        "replay: what this play is for"
    );
    let played = larp_gpu::replay::play::play(dir, &options);
    let written = larp_gpu::replay::bench::finish();
    let report = played?;
    let text = report.text();
    print!("{text}");
    std::fs::write(out.join("play.txt"), &text)?;
    written?;
    if repeat_index == 0 {
        for k in 1..repeat.max(1) {
            let sub = out.join(format!("repeat-{k}"));
            let status = std::process::Command::new(std::env::current_exe()?)
                .arg("replay")
                .arg(dir)
                .args(frames.map(|(a, b)| format!("--frames={a}:{b}")))
                .arg(format!("--out={}", sub.display()))
                .arg(format!("--repeat-index={k}"))
                .status()
                .context("running the repeat")?;
            anyhow::ensure!(status.success(), "replay: repeat {k} failed ({status})");
            let rows = std::fs::read_to_string(sub.join("timing.csv"))?;
            let body: String = rows.lines().skip(1).map(|l| format!("{l}\n")).collect();
            use std::io::Write as _;
            std::fs::OpenOptions::new()
                .append(true)
                .open(out.join("timing.csv"))?
                .write_all(body.as_bytes())?;
        }
    }
    Ok(0)
}

/// What `larp run` does before the device that is no title call: the
/// shader and pipeline caches and the replacement shaders (as the run's
/// settings name them, where `LARP_GAME_DIR` names the title), and a host
/// GPU failure ending the process. No allocator: the player gives memory
/// out.
fn prepare() -> Result<()> {
    let cfg = larp_core::Config::load()?;
    let manifest = cfg
        .game_dir
        .as_deref()
        .and_then(|d| std::fs::read_to_string(d.join("MicrosoftGame.config")).ok())
        .unwrap_or_default();
    let title = larp_hle::runtime::Title::from_manifest(&manifest);
    let settings = cfg
        .data_dir
        .join(format!("{:08X}", title.id))
        .join("settings.ini");
    let keep = larp_hle::settings::layer_value(&settings, "keep_graphics_pipelines");
    let keep_env = std::env::var_os("LARP_KEEP_GRAPHICS_PIPELINES");
    larp_hle::modules::d3d12x::configure_graphics_pipeline_residency(
        crate::run::keep_graphics_pipelines(keep_env.as_deref(), keep.as_deref()),
    );
    larp_hle::modules::d3d12x::use_shader_cache(
        cfg.cache_subdir("shaders")?,
        crate::run::pipelines_dir(&cfg, &settings)?,
    );
    larp_hle::modules::d3d12x::shader_replace::open().map_err(anyhow::Error::msg)?;
    larp_gpu::on_failure(gpu_failed);
    Ok(())
}

fn gpu_failed(what: &str) -> ! {
    tracing::error!(what, "replay: host GPU failure");
    eprintln!("replay: host GPU failure: {what}");
    std::process::exit(3)
}

/// Which engine played, for the output's `run.txt`.
fn run_text(dir: &Path, frames: Option<(u64, u64)>, repeat: u32) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "build\t{}", crate::header::build_name());
    let _ = writeln!(s, "commit\t{}", crate::header::commit());
    let _ = writeln!(
        s,
        "engine\t{}",
        std::env::var("LARP_ENGINE_DLL").unwrap_or_else(|_| "larp_engine.dll".into())
    );
    let _ = writeln!(s, "capture\t{}", dir.display());
    let _ = writeln!(
        s,
        "frames\t{}",
        frames.map_or("all".into(), |(a, b)| format!("{a}:{b}"))
    );
    let _ = writeln!(s, "repeat\t{repeat}");
    s
}

// ----------------------------------------------------------------------------
// The compare

/// Where one side's files are: a replay's output, or a capture (its
/// `golden/`).
#[derive(Debug)]
pub(crate) struct Side {
    pub(crate) name: String,
    root: PathBuf,
}

impl Side {
    pub(crate) fn at(path: &Path) -> Side {
        let golden = path.join("golden");
        let root = if !path.join("oracle.tsv").exists() && golden.join("oracle.tsv").exists() {
            golden
        } else {
            path.to_path_buf()
        };
        Side {
            name: path.display().to_string(),
            root,
        }
    }

    /// `checkpoints.tsv` (HOME-3152's probe) first, so a frame's
    /// checkpoints come before its end, then `oracle.tsv`.
    fn oracle(&self) -> Result<Vec<oracle::Entry>> {
        let mut out = Vec::new();
        for name in ["checkpoints.tsv", "oracle.tsv"] {
            let p = self.root.join(name);
            match std::fs::read_to_string(&p) {
                Ok(text) => {
                    out.extend(oracle::parse(&text).with_context(|| p.display().to_string())?)
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e).with_context(|| p.display().to_string()),
            }
        }
        Ok(out)
    }

    fn timing(&self) -> Result<Vec<timing::Row>> {
        let p = self.root.join("timing.csv");
        match std::fs::read_to_string(&p) {
            Ok(text) => timing::parse(&text).with_context(|| p.display().to_string()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
            Err(e) => Err(e).with_context(|| p.display().to_string()),
        }
    }

    fn pictures(&self) -> BTreeMap<u64, PathBuf> {
        let mut out = BTreeMap::new();
        let Ok(dir) = std::fs::read_dir(self.root.join("present")) else {
            return out;
        };
        for e in dir.flatten() {
            let p = e.path();
            if p.extension().is_some_and(|x| x == "png")
                && let Some(frame) = p
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .and_then(|s| s.parse().ok())
            {
                out.insert(frame, p);
            }
        }
        out
    }
}

/// A piece's place: frame, checkpoint's order in the frame, kind, address,
/// subresource, variant.
type Place = (u64, usize, u16, u64, u32, u64);

/// One frame's compare of hashes.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct FrameHashes {
    pub(crate) frame: u64,
    pub(crate) equal: usize,
    /// Keys whose hashes differ: `(checkpoint, kind, address, sub, variant)`.
    pub(crate) different: Vec<(String, u16, u64, u32, u64)>,
    /// Keys whose bytes are equal and whose bookkeeping (layout, flags) is not.
    pub(crate) meta_only: usize,
    pub(crate) only_a: usize,
    pub(crate) only_b: usize,
    /// The first checkpoint (in A's order) with a difference, when the
    /// oracle has checkpoints.
    pub(crate) first_checkpoint: Option<String>,
}

/// Compares two oracles frame by frame.
pub(crate) fn compare_hashes(a: &[oracle::Entry], b: &[oracle::Entry]) -> Vec<FrameHashes> {
    // Checkpoints in the order each frame of A (then B) names them.
    let mut order: BTreeMap<(u64, String), usize> = BTreeMap::new();
    let mut next: BTreeMap<u64, usize> = BTreeMap::new();
    for e in a.iter().chain(b) {
        let key = (e.frame, e.checkpoint.clone());
        if !order.contains_key(&key) {
            let n = next.entry(e.frame).or_insert(0);
            order.insert(key, *n);
            *n += 1;
        }
    }
    let index = |entries: &[oracle::Entry]| -> BTreeMap<Place, (String, String)> {
        entries
            .iter()
            .map(|e| {
                let at = (
                    e.frame,
                    order[&(e.frame, e.checkpoint.clone())],
                    e.kind,
                    e.address,
                    e.sub,
                    e.variant,
                );
                (at, (e.hash.clone(), e.meta_hash.clone()))
            })
            .collect()
    };
    let checkpoint_name: BTreeMap<(u64, usize), &str> = order
        .iter()
        .map(|((f, c), &i)| ((*f, i), c.as_str()))
        .collect();
    let (ia, ib) = (index(a), index(b));
    let frames: BTreeSet<u64> = ia.keys().chain(ib.keys()).map(|k| k.0).collect();
    let mut out: BTreeMap<u64, FrameHashes> = frames
        .iter()
        .map(|&frame| {
            (
                frame,
                FrameHashes {
                    frame,
                    ..Default::default()
                },
            )
        })
        .collect();
    for (k, ha) in &ia {
        let f = out.get_mut(&k.0).expect("a frame of A");
        match ib.get(k) {
            Some(hb) if hb.0 == ha.0 => {
                f.equal += 1;
                f.meta_only += usize::from(hb.1 != ha.1 && hb.1 != "-" && ha.1 != "-");
            }
            Some(_) => {
                let cp = checkpoint_name[&(k.0, k.1)];
                if f.first_checkpoint.is_none() && !cp.is_empty() {
                    f.first_checkpoint = Some(cp.to_string());
                }
                f.different.push((cp.to_string(), k.2, k.3, k.4, k.5));
            }
            None => f.only_a += 1,
        }
    }
    for k in ib.keys() {
        if !ia.contains_key(k) {
            out.get_mut(&k.0).expect("a frame of B").only_b += 1;
        }
    }
    out.into_values().collect()
}

/// Two pictures' difference.
#[derive(Debug, PartialEq)]
pub(crate) struct PixelDiff {
    pub(crate) max: u8,
    pub(crate) differing: u64,
    pub(crate) pixels: u64,
    /// The difference as a picture: A's pixels, darkened and grey where
    /// equal, red as bright as the largest channel difference (times 8)
    /// where not.
    pub(crate) image: Vec<u8>,
}

/// Compares two pictures of one size.
pub(crate) fn pixel_diff(a: &png::Image, b: &png::Image) -> Result<PixelDiff> {
    anyhow::ensure!(
        (a.width, a.height) == (b.width, b.height),
        "the pictures are {}x{} and {}x{}",
        a.width,
        a.height,
        b.width,
        b.height
    );
    let (mut max, mut differing) = (0u8, 0u64);
    let mut image = Vec::with_capacity(a.width as usize * a.height as usize * 3);
    for y in 0..a.height {
        for x in 0..a.width {
            let (pa, pb) = (a.rgb(x, y), b.rgb(x, y));
            let d = (0..3).map(|i| pa[i].abs_diff(pb[i])).max().unwrap_or(0);
            max = max.max(d);
            if d == 0 {
                let grey = ((u16::from(pa[0]) + u16::from(pa[1]) + u16::from(pa[2])) / 12) as u8;
                image.extend([grey; 3]);
            } else {
                differing += 1;
                image.extend([(u16::from(d) * 8).clamp(64, 255) as u8, 0, 0]);
            }
        }
    }
    Ok(PixelDiff {
        max,
        differing,
        pixels: u64::from(a.width) * u64::from(a.height),
        image,
    })
}

/// One pass's time on each side: the mean, over the frames and repeats that
/// ran it, of its summed stretches per frame.
#[derive(Debug, PartialEq)]
pub(crate) struct PassTime {
    pub(crate) queue: String,
    pub(crate) pass: String,
    pub(crate) a_ms: Option<f64>,
    pub(crate) b_ms: Option<f64>,
}

impl PassTime {
    pub(crate) fn delta(&self) -> Option<f64> {
        Some(self.b_ms? - self.a_ms?)
    }
}

fn per_pass(rows: &[timing::Row]) -> BTreeMap<(String, String), f64> {
    let mut sums: BTreeMap<(String, String), BTreeMap<(u64, u32), f64>> = BTreeMap::new();
    for r in rows {
        let pass = if r.pass.is_empty() {
            r.list.clone()
        } else {
            r.pass.clone()
        };
        *sums
            .entry((r.queue.clone(), pass))
            .or_default()
            .entry((r.frame, r.repeat))
            .or_default() += r.ms();
    }
    sums.into_iter()
        .map(|(k, per)| {
            let n = per.len() as f64;
            (k, per.values().sum::<f64>() / n)
        })
        .collect()
}

/// The table of passes, the largest change first; a pass without a PIX
/// event is its list's name.
pub(crate) fn compare_timing(a: &[timing::Row], b: &[timing::Row]) -> Vec<PassTime> {
    let (pa, pb) = (per_pass(a), per_pass(b));
    let keys: BTreeSet<&(String, String)> = pa.keys().chain(pb.keys()).collect();
    let mut out: Vec<PassTime> = keys
        .into_iter()
        .map(|k| PassTime {
            queue: k.0.clone(),
            pass: k.1.clone(),
            a_ms: pa.get(k).copied(),
            b_ms: pb.get(k).copied(),
        })
        .collect();
    let weight = |p: &PassTime| p.delta().map_or(p.a_ms.or(p.b_ms).unwrap_or(0.0), f64::abs);
    out.sort_by(|x, y| {
        weight(y)
            .total_cmp(&weight(x))
            .then_with(|| (&x.queue, &x.pass).cmp(&(&y.queue, &y.pass)))
    });
    out
}

/// Where the two plays' work first parts in a frame (first repeat): the
/// first stretch, in order on its queue, whose queue, list, pass or mark
/// differs. `(frame, queue, index, A's, B's)`.
pub(crate) fn first_divergence(
    a: &[timing::Row],
    b: &[timing::Row],
) -> Option<(u64, String, usize, String, String)> {
    type Seq = BTreeMap<(u64, String), Vec<String>>;
    let seq = |rows: &[timing::Row]| -> Seq {
        let mut m: Seq = BTreeMap::new();
        for r in rows.iter().filter(|r| r.repeat == 0) {
            m.entry((r.frame, r.queue.clone()))
                .or_default()
                .push(format!("{} | {} | {}", r.list, r.pass, r.name));
        }
        m
    };
    let (sa, sb) = (seq(a), seq(b));
    let keys: BTreeSet<&(u64, String)> = sa.keys().chain(sb.keys()).collect();
    let none = Vec::new();
    for k in keys {
        let (x, y) = (sa.get(k).unwrap_or(&none), sb.get(k).unwrap_or(&none));
        let n = x.len().max(y.len());
        for i in 0..n {
            let (p, q) = (x.get(i), y.get(i));
            if p != q {
                let show = |s: Option<&String>| s.cloned().unwrap_or_else(|| "(nothing)".into());
                return Some((k.0, k.1.clone(), i, show(p), show(q)));
            }
        }
    }
    None
}

fn ms(v: Option<f64>) -> String {
    v.map_or("-".into(), |v| format!("{v:.3}"))
}

/// `larp replay-pack <dir>`: packs `calls.bin` into a new capture folder
/// (every other file copied) and unpacks it again to check the bytes.
pub(crate) fn pack(
    dir: &Path,
    out: Option<PathBuf>,
    level: i32,
    threads: usize,
    cache_mb: u64,
    verify: bool,
) -> Result<i32> {
    use larp_gpu::replay::pack;
    let from = dir.join("calls.bin");
    anyhow::ensure!(
        from.is_file(),
        "replay-pack: {} has no calls.bin",
        dir.display()
    );
    let out = out.unwrap_or_else(|| {
        let mut name = dir.file_name().unwrap_or_default().to_os_string();
        name.push("-packed");
        dir.with_file_name(name)
    });
    anyhow::ensure!(
        !out.join("calls.bin").exists(),
        "replay-pack: {} already holds a calls.bin",
        out.display()
    );
    copy_tree(dir, &out, true)?;
    let opts = pack::Options {
        level,
        threads: threads.max(1),
        cache: (cache_mb << 20) / 4096,
        ..pack::Options::default()
    };
    let started = std::time::Instant::now();
    let stats = pack::pack_file(&from, &out.join("calls.pack"), &opts).context("replay-pack")?;
    let secs = started.elapsed().as_secs_f64();
    println!(
        "replay-pack: {} ({:.1} s, {:.0} MB/s) -> {}",
        stats.text(),
        secs,
        stats.out_bytes as f64 / 1e6 / secs,
        out.display()
    );
    if verify {
        let started = std::time::Instant::now();
        let mut bytes = 0u64;
        for block in pack::Unpacker::open(&out.join("calls.pack"), threads.max(1), true)? {
            bytes += block.context("replay-pack: the check failed")?.len() as u64;
        }
        let secs = started.elapsed().as_secs_f64();
        println!(
            "replay-pack: unpacked to the same bytes (blake3) in {secs:.1} s, {:.0} MB/s",
            bytes as f64 / 1e6 / secs
        );
    }
    Ok(0)
}

/// Copies `from` into `to` (`calls.bin` left out at the top when `top`).
fn copy_tree(from: &Path, to: &Path, top: bool) -> Result<()> {
    std::fs::create_dir_all(to)?;
    for e in std::fs::read_dir(from)? {
        let e = e?;
        if top && e.file_name() == "calls.bin" {
            continue;
        }
        let target = to.join(e.file_name());
        if e.file_type()?.is_dir() {
            copy_tree(&e.path(), &target, false)?;
        } else {
            std::fs::copy(e.path(), &target)
                .with_context(|| format!("replay-pack: copying {}", e.path().display()))?;
        }
    }
    Ok(())
}

/// `larp replay-diff <a> <b>`: prints the compare (and writes it to
/// `out/report.txt`, with the pictures' differences); 0 when every hash and
/// picture is equal, 2 when not.
pub(crate) fn diff(a: &Path, b: &Path, out: Option<PathBuf>, top: usize) -> Result<i32> {
    let (sa, sb) = (Side::at(a), Side::at(b));
    let out = out.unwrap_or_else(|| b.join("diff"));
    std::fs::create_dir_all(&out).with_context(|| format!("making {}", out.display()))?;
    let mut r = String::new();
    let mut same = true;
    let _ = writeln!(
        r,
        "A: {} ({})\nB: {} ({})",
        sa.name,
        sa.root.display(),
        sb.name,
        sb.root.display()
    );

    let (oa, ob) = (sa.oracle()?, sb.oracle()?);
    let _ = writeln!(r, "\n== hashes ({} and {} lines)", oa.len(), ob.len());
    if oa.is_empty() && ob.is_empty() {
        let _ = writeln!(r, "no oracle.tsv on either side");
    }
    let mut keys = String::from("frame\tcheckpoint\tkind\taddress\tsub\tvariant\n");
    for f in compare_hashes(&oa, &ob) {
        let verdict = if f.different.is_empty() && f.only_a == 0 && f.only_b == 0 {
            "equal"
        } else {
            "DIFFERENT"
        };
        same &= verdict == "equal";
        let _ = write!(
            r,
            "frame {:>5}: {verdict:<9} {} equal, {} different, {} only in A, {} only in B",
            f.frame,
            f.equal,
            f.different.len(),
            f.only_a,
            f.only_b
        );
        if f.meta_only != 0 {
            let _ = write!(r, " ({} equal in bytes, laid out differently)", f.meta_only);
        }
        if let Some(cp) = &f.first_checkpoint {
            let _ = write!(r, "; first differing checkpoint: {cp}");
        }
        r.push('\n');
        for (cp, kind, address, sub, variant) in &f.different {
            let _ = writeln!(
                keys,
                "{}\t{cp}\t{kind}\t{address:#x}\t{sub}\t{variant:#x}",
                f.frame
            );
        }
    }
    std::fs::write(out.join("different-keys.tsv"), keys)?;

    let (pa, pb) = (sa.pictures(), sb.pictures());
    let _ = writeln!(r, "\n== pictures ({} and {})", pa.len(), pb.len());
    for (frame, path_a) in &pa {
        let Some(path_b) = pb.get(frame) else {
            let _ = writeln!(r, "frame {frame:>5}: only in A");
            same = false;
            continue;
        };
        let read = |p: &Path| -> Result<png::Image> {
            png::decode(&std::fs::read(p)?).with_context(|| p.display().to_string())
        };
        let (ia, ib) = (read(path_a)?, read(path_b)?);
        let trivial = ia
            .trivial()
            .map(|w| format!("A {w}"))
            .or_else(|| ib.trivial().map(|w| format!("B {w}")));
        match pixel_diff(&ia, &ib) {
            // A picture with nothing in it proves nothing: not counted as
            // equal (exactness fails on it).
            Ok(d) if d.differing == 0 && trivial.is_some() => {
                same = false;
                let _ = writeln!(
                    r,
                    "frame {frame:>5}: TRIVIAL ({})",
                    trivial.unwrap_or_default()
                );
            }
            Ok(d) if d.differing == 0 => {
                let _ = writeln!(r, "frame {frame:>5}: equal");
            }
            Ok(d) => {
                same = false;
                let image = read(path_a)?;
                let file = out.join(format!("{frame:06}-diff.png"));
                std::fs::write(
                    &file,
                    larp_gpu::screenshot::encode_png(image.width, image.height, &d.image),
                )?;
                let _ = writeln!(
                    r,
                    "frame {frame:>5}: DIFFERENT  max abs diff {}, {} of {} pixels ({:.4}%) -> {}",
                    d.max,
                    d.differing,
                    d.pixels,
                    d.differing as f64 * 100.0 / d.pixels.max(1) as f64,
                    file.display()
                );
            }
            Err(e) => {
                same = false;
                let _ = writeln!(r, "frame {frame:>5}: DIFFERENT  {e}");
            }
        }
    }
    for frame in pb.keys().filter(|f| !pa.contains_key(f)) {
        same = false;
        let _ = writeln!(r, "frame {frame:>5}: only in B");
    }

    let (ta, tb) = (sa.timing()?, sb.timing()?);
    if !ta.is_empty() || !tb.is_empty() {
        let _ = writeln!(r, "\n== work order");
        match first_divergence(&ta, &tb) {
            None => {
                let _ = writeln!(r, "the same lists, passes and marks in the same order");
            }
            Some((frame, queue, i, x, y)) => {
                let _ = writeln!(
                    r,
                    "first parts at frame {frame}, {queue} queue, stretch {i}:\n  A: {x}\n  B: {y}"
                );
            }
        }
        let table = compare_timing(&ta, &tb);
        let total = |side: fn(&PassTime) -> Option<f64>, q: &str| -> Option<f64> {
            let v: Vec<f64> = table
                .iter()
                .filter(|p| p.queue == q)
                .filter_map(side)
                .collect();
            (!v.is_empty()).then(|| v.iter().sum())
        };
        let _ = writeln!(
            r,
            "\n== card time per frame, by pass (mean over frames and repeats; ms)"
        );
        let _ = writeln!(
            r,
            "{:<8} {:>10} {:>10} {:>10} {:>8}  pass",
            "queue", "A", "B", "B-A", "%"
        );
        for q in ["direct", "compute"] {
            let (x, y) = (total(|p| p.a_ms, q), total(|p| p.b_ms, q));
            if x.is_some() || y.is_some() {
                let d = x.zip(y).map(|(x, y)| y - x);
                let pct = x.zip(d).map_or("-".into(), |(x, d)| {
                    format!("{:+.1}", d * 100.0 / x.max(1e-9))
                });
                let _ = writeln!(
                    r,
                    "{q:<8} {:>10} {:>10} {:>10} {pct:>8}  (all)",
                    ms(x),
                    ms(y),
                    ms(d)
                );
            }
        }
        for p in table.iter().take(top) {
            let pct = p.a_ms.zip(p.delta()).map_or("-".into(), |(x, d)| {
                format!("{:+.1}", d * 100.0 / x.max(1e-9))
            });
            let _ = writeln!(
                r,
                "{:<8} {:>10} {:>10} {:>10} {pct:>8}  {}",
                p.queue,
                ms(p.a_ms),
                ms(p.b_ms),
                ms(p.delta()),
                p.pass
            );
        }
        if table.len() > top {
            let _ = writeln!(
                r,
                "({} more passes in timing-by-pass.tsv)",
                table.len() - top
            );
        }
        let mut tsv = String::from("queue\tpass\ta_ms\tb_ms\tdelta_ms\n");
        for p in &table {
            let _ = writeln!(
                tsv,
                "{}\t{}\t{}\t{}\t{}",
                p.queue,
                p.pass,
                ms(p.a_ms),
                ms(p.b_ms),
                ms(p.delta())
            );
        }
        std::fs::write(out.join("timing-by-pass.tsv"), tsv)?;
    }
    let _ = writeln!(
        r,
        "\n{}",
        if same {
            "SAME: every hash and picture is equal (and no picture trivial)"
        } else {
            "DIFFERENT (or TRIVIAL)"
        }
    );
    print!("{r}");
    std::fs::write(out.join("report.txt"), &r)?;
    Ok(if same { 0 } else { 2 })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(frame: u64, kind: u16, address: u64, hash: &str, cp: &str) -> oracle::Entry {
        oracle::Entry {
            frame,
            kind,
            address,
            sub: 0,
            variant: 0,
            hash: hash.into(),
            meta_hash: "-".into(),
            checkpoint: cp.into(),
        }
    }

    #[test]
    fn frames_are_a_range_or_one() {
        assert_eq!(parse_frames("3:7"), Ok((3, 7)));
        assert_eq!(parse_frames("5"), Ok((5, 6)));
        assert!(parse_frames("7:3").is_err());
        assert!(parse_frames("3:3").is_err());
        assert!(parse_frames("x").is_err());
    }

    #[test]
    fn hashes_compare_per_frame_with_the_first_differing_checkpoint() {
        let a = vec![
            e(0, 1, 0x10, "aa", ""),
            e(0, 1, 0x20, "bb", ""),
            e(1, 1, 0x10, "cc", "Shadows"),
            e(1, 1, 0x10, "dd", "Lighting"),
            e(1, 1, 0x10, "ee", ""),
            e(2, 1, 0x30, "ff", ""),
        ];
        let b = vec![
            e(0, 1, 0x10, "aa", ""),
            e(0, 1, 0x20, "bb", ""),
            e(1, 1, 0x10, "cc", "Shadows"),
            e(1, 1, 0x10, "XX", "Lighting"),
            e(1, 1, 0x10, "YY", ""),
            e(2, 2, 0x30, "ff", ""),
        ];
        let got = compare_hashes(&a, &b);
        assert_eq!(got.len(), 3);
        assert_eq!(
            (
                got[0].equal,
                got[0].different.len(),
                got[0].only_a,
                got[0].only_b
            ),
            (2, 0, 0, 0)
        );
        assert_eq!(got[1].equal, 1);
        assert_eq!(
            got[1].different,
            [
                ("Lighting".to_string(), 1, 0x10, 0, 0),
                (String::new(), 1, 0x10, 0, 0)
            ]
        );
        assert_eq!(got[1].first_checkpoint.as_deref(), Some("Lighting"));
        assert_eq!(
            (
                got[2].only_a,
                got[2].only_b,
                got[2].first_checkpoint.as_deref()
            ),
            (1, 1, None)
        );
    }

    #[test]
    fn variants_are_apart_and_layout_alone_is_not_a_difference() {
        let mut a = vec![e(0, 1, 0x10, "aa", ""), e(0, 1, 0x10, "bb", "")];
        a[1].variant = 7;
        a[0].meta_hash = "m1".into();
        let mut b = a.clone();
        b[0].meta_hash = "m2".into();
        let got = compare_hashes(&a, &b);
        assert_eq!(
            (got[0].equal, got[0].different.len(), got[0].meta_only),
            (2, 0, 1)
        );
        b[1].hash = "cc".into();
        assert_eq!(
            compare_hashes(&a, &b)[0].different,
            [(String::new(), 1, 0x10, 0, 7)]
        );
    }

    fn img(w: u32, h: u32, px: &[[u8; 3]]) -> png::Image {
        png::Image {
            width: w,
            height: h,
            channels: 3,
            pixels: px.iter().flatten().copied().collect(),
        }
    }

    #[test]
    fn pixels_compare_by_the_largest_channel_difference() {
        let a = img(
            2,
            2,
            &[[0, 0, 0], [10, 20, 30], [200, 200, 200], [255, 255, 255]],
        );
        let b = img(
            2,
            2,
            &[[0, 0, 0], [10, 23, 30], [200, 200, 100], [255, 255, 255]],
        );
        let d = pixel_diff(&a, &b).unwrap();
        assert_eq!((d.max, d.differing, d.pixels), (100, 2, 4));
        assert_eq!(
            &d.image[3..6],
            &[64, 0, 0],
            "a small difference still shows"
        );
        assert_eq!(&d.image[6..9], &[255, 0, 0]);
        assert_eq!(&d.image[9..12], &[63, 63, 63], "equal: A darkened, grey");
        assert!(pixel_diff(&a, &img(1, 1, &[[0, 0, 0]])).is_err());
        assert_eq!(pixel_diff(&a, &a).unwrap().differing, 0);
    }

    fn row(
        frame: u64,
        repeat: u32,
        queue: &str,
        pass: &str,
        name: &str,
        begin: f64,
        end: f64,
    ) -> timing::Row {
        timing::Row {
            frame,
            repeat,
            queue: queue.into(),
            list: "title".into(),
            pass: pass.into(),
            name: name.into(),
            calls: 1,
            begin_us: begin,
            end_us: end,
        }
    }

    #[test]
    fn passes_are_timed_per_frame_then_averaged_and_the_largest_change_leads() {
        let a = vec![
            row(0, 0, "direct", "Shadows", "x", 0.0, 1000.0),
            row(0, 0, "direct", "Shadows", "y", 1000.0, 1500.0),
            row(1, 0, "direct", "Shadows", "x", 0.0, 500.0),
            row(0, 0, "direct", "Lighting", "z", 1500.0, 3500.0),
            row(0, 0, "compute", "", "c", 0.0, 100.0),
        ];
        let b = vec![
            row(0, 0, "direct", "Shadows", "x", 0.0, 1000.0),
            row(1, 0, "direct", "Shadows", "x", 0.0, 1000.0),
            row(0, 0, "direct", "Lighting", "z", 0.0, 1000.0),
            row(0, 0, "direct", "Post", "p", 0.0, 10.0),
        ];
        let t = compare_timing(&a, &b);
        let got: Vec<(&str, &str, Option<f64>, Option<f64>)> = t
            .iter()
            .map(|p| (p.queue.as_str(), p.pass.as_str(), p.a_ms, p.b_ms))
            .collect();
        assert_eq!(
            got,
            [
                ("direct", "Lighting", Some(2.0), Some(1.0)),
                ("compute", "title", Some(0.1), None),
                ("direct", "Post", None, Some(0.01)),
                ("direct", "Shadows", Some(1.0), Some(1.0)),
            ]
        );
        assert_eq!(t[0].delta(), Some(-1.0));
    }

    #[test]
    fn the_first_divergence_is_found_per_frame_and_queue_in_order() {
        let a = vec![
            row(0, 0, "direct", "A", "x", 0.0, 1.0),
            row(0, 0, "direct", "B", "y", 1.0, 2.0),
            row(0, 1, "direct", "C", "y", 1.0, 2.0),
        ];
        let mut b = a.clone();
        assert_eq!(
            first_divergence(&a, &b),
            None,
            "repeats past the first do not count"
        );
        b[1].name = "w".into();
        let (frame, queue, i, x, y) = first_divergence(&a, &b).unwrap();
        assert_eq!((frame, queue.as_str(), i), (0, "direct", 1));
        assert_eq!((x.as_str(), y.as_str()), ("title | B | y", "title | B | w"));
        b.truncate(1);
        assert_eq!(first_divergence(&a, &b).unwrap().4, "(nothing)");
    }

    #[test]
    fn a_diff_of_two_outputs_writes_its_report_and_says_different() {
        let root = std::env::temp_dir().join(format!("larp-replay-diff-{}", std::process::id()));
        let (a, b) = (root.join("a"), root.join("cap"));
        let golden = b.join("golden");
        for d in [&a, &golden] {
            std::fs::create_dir_all(d.join("present")).unwrap();
        }
        let lines = |h: &str| {
            format!(
                "{}\n{}",
                oracle::HEADER,
                oracle::lines(&[e(0, 1, 0x10, h, "")])
            )
        };
        std::fs::write(a.join("oracle.tsv"), lines("aa")).unwrap();
        std::fs::write(golden.join("oracle.tsv"), lines("bb")).unwrap();
        let px = [10u8, 20, 30, 10, 20, 30];
        std::fs::write(
            a.join("present/000000.png"),
            larp_gpu::screenshot::encode_png(2, 1, &px),
        )
        .unwrap();
        let mut px2 = px;
        px2[4] = 40;
        std::fs::write(
            golden.join("present/000000.png"),
            larp_gpu::screenshot::encode_png(2, 1, &px2),
        )
        .unwrap();
        let out = root.join("out");
        assert_eq!(diff(&a, &b, Some(out.clone()), 10).unwrap(), 2);
        let report = std::fs::read_to_string(out.join("report.txt")).unwrap();
        assert!(
            report.contains("frame     0: DIFFERENT 0 equal, 1 different"),
            "{report}"
        );
        assert!(
            report.contains("max abs diff 20, 1 of 2 pixels"),
            "{report}"
        );
        assert!(out.join("000000-diff.png").exists());
        assert_eq!(
            std::fs::read_to_string(out.join("different-keys.tsv"))
                .unwrap()
                .lines()
                .nth(1),
            Some("0\t\t1\t0x10\t0\t0x0")
        );
        assert_eq!(diff(&a, &a, Some(root.join("same")), 10).unwrap(), 0);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn two_equal_black_pictures_are_trivial_not_same() {
        let root = std::env::temp_dir().join(format!("larp-replay-trivial-{}", std::process::id()));
        let a = root.join("a");
        std::fs::create_dir_all(a.join("present")).unwrap();
        std::fs::write(
            a.join("present/000000.png"),
            larp_gpu::screenshot::encode_png(2, 1, &[0u8; 6]),
        )
        .unwrap();
        let out = root.join("out");
        assert_eq!(diff(&a, &a, Some(out.clone()), 10).unwrap(), 2);
        let report = std::fs::read_to_string(out.join("report.txt")).unwrap();
        assert!(
            report.contains("frame     0: TRIVIAL (A 100.00% of its pixels black)"),
            "{report}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
