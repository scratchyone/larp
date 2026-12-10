//! The capture's raster tables (`LARP_GPU_PROFILE_STATS`): the pixels each
//! pass and each pipeline shaded (the card's pipeline statistics), against
//! the targets' size, and for each pipeline why its pixel program runs
//! before or after the depth test on the host.
//!
//! What the classes mean (the host is told to test first only by the
//! translation's early depth flag, which it sets for a console program
//! with `DEPTH_BEFORE_SHADER` and no exports, `larp_shader` `lower::early_depth`):
//! - `early: forced`: declared to test first.
//! - `late: quad mask`: the quad mask variant, which kills pixels first.
//! - `late: depth export`: the program writes depth (or stencil, coverage);
//!   `conservative` when the console's `CONSERVATIVE_Z_EXPORT` says which way.
//! - `late: stores`: the program stores to memory and is not declared to
//!   test first, so every pixel the rasterizer covers runs it.
//! - `driver: kill + writes depth`: the console program may kill (its
//!   `KILL_ENABLE`) and the pipeline writes depth or stencil: the card may
//!   test first but must write after the program.
//! - `driver: early`: nothing keeps the card from testing first (unless
//!   the translation added a kill the console program has not: loop limits,
//!   lanes that end without their export).
//! - `no depth test`: neither depth nor stencil test is on.

use std::collections::HashMap;
use std::fmt::Write as _;

use super::report::{Capture, Kind, Stretch, cut};
use super::{Raster, Stats};

/// The pipeline state's depth and stencil words
/// (`crate::pipeline::host` `state_text`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Depth {
    pub(crate) test: bool,
    pub(crate) write: bool,
    pub(crate) func: u32,
    pub(crate) stencil: bool,
    pub(crate) stencil_write: bool,
    pub(crate) bounds: bool,
    pub(crate) blend: bool,
}

impl Depth {
    pub(crate) fn parse(state: &str) -> Option<Depth> {
        let words: Vec<&str> = state.split([' ', ';']).filter(|w| !w.is_empty()).collect();
        let after = |key: &str| words.iter().position(|w| *w == key).and_then(|i| words.get(i + 1)).copied();
        let num = |w: &str| {
            w.strip_prefix("0x")
                .map_or_else(|| w.parse().ok(), |h| u32::from_str_radix(h, 16).ok())
        };
        Some(Depth {
            test: after("depth")? == "true",
            write: num(after("write")?)? != 0,
            func: num(after("func")?)?,
            stencil: after("stencil")? == "true",
            stencil_write: words
                .iter()
                .position(|w| *w == "stencil")
                .and_then(|i| words.get(i + 5))
                .and_then(|w| num(w))
                .is_some_and(|m| m != 0),
            bounds: words.contains(&"bounds"),
            blend: after("blend")? == "true",
        })
    }

    fn short(&self) -> String {
        format!(
            "z{}{} f{}{}{}{}",
            u8::from(self.test),
            if self.write { "w" } else { "" },
            self.func,
            if self.stencil { " s" } else { "" },
            if self.stencil_write { "w" } else { "" },
            if self.blend { " blend" } else { "" },
        ) + if self.bounds { " bounds" } else { "" }
    }
}

const DEPTH_BEFORE_SHADER: u32 = 1 << 12;
const EXPORTS: u32 = 0b111 | 1 << 8;
const KILL_ENABLE: u32 = 1 << 6;

/// Why the pixel program runs before or after the depth test (module doc).
pub(crate) fn class(r: &Raster) -> &'static str {
    let d = Depth::parse(&r.state);
    let Some(db) = r.db_shader_control else {
        return "no console pixel program";
    };
    if r.quad {
        return "late: quad mask";
    }
    if d.is_some_and(|d| !d.test && !d.stencil) {
        return "no depth test";
    }
    if db & EXPORTS != 0 {
        return if (db >> 13) & 3 != 0 { "late: depth export, conservative" } else { "late: depth export" };
    }
    if db & DEPTH_BEFORE_SHADER != 0 {
        return "early: forced";
    }
    if r.stores {
        return "late: stores";
    }
    if db & KILL_ENABLE != 0 && d.is_some_and(|d| d.write || d.stencil_write) {
        return "driver: kill + writes depth";
    }
    "driver: early"
}

/// `DB_SHADER_CONTROL` in words: the Z order and the bits that bear on
/// early tests.
pub(crate) fn db_text(db: u32) -> String {
    let order = ["late", "early-then-late", "re-z", "early-then-re-z"][((db >> 4) & 3) as usize];
    let mut t = format!("{db:#07x} {order}");
    for (bit, name) in [
        (0, "z-export"),
        (1, "stencil-export"),
        (2, "stencil-op-export"),
        (6, "kill"),
        (8, "mask-export"),
        (9, "exec-on-hier-fail"),
        (10, "exec-on-noop"),
        (12, "depth-before-shader"),
    ] {
        if db & 1 << bit != 0 {
            t.push(' ');
            t.push_str(name);
        }
    }
    match (db >> 13) & 3 {
        1 => t.push_str(" conservative-z-less"),
        2 => t.push_str(" conservative-z-greater"),
        _ => {}
    }
    t
}

fn pixels(pass: &str) -> Option<u64> {
    let size = pass.strip_prefix("draws ")?.split([',', ' ']).next()?;
    let (w, h) = size.split_once('x')?;
    Some(w.parse::<u64>().ok()? * h.parse::<u64>().ok()?)
}

#[derive(Default)]
struct Row<'a> {
    ms: f64,
    calls: u64,
    stats: Stats,
    raster: Option<&'a Raster>,
    pass: Option<&'a str>,
    programs: String,
    pixels: Option<u64>,
    /// Depth tests in it, in order of first use (`<`, `<=`, `>`, ... by
    /// D3D12 comparison func number; a pass that flips direction clears
    /// the card's coarse depth culling).
    funcs: Vec<u32>,
}

fn ms(ticks: u64, hz: u64) -> f64 {
    if hz == 0 { 0.0 } else { ticks as f64 * 1e3 / hz as f64 }
}

fn m(n: u64) -> f64 {
    n as f64 / 1e6
}

/// The raster tables, when the capture took statistics.
pub(crate) fn render(o: &mut String, c: &Capture, top: usize) {
    let draws: Vec<(&Stretch, f64)> = c
        .runs
        .iter()
        .filter(|r| r.queue == 0)
        .flat_map(|r| r.stretches.iter())
        .filter(|s| s.stats.is_some() && matches!(s.kind, Some(Kind::Mesh | Kind::Vertex)))
        .map(|s| (s, ms(s.end.saturating_sub(s.start), c.hz[0])))
        .collect();
    if draws.is_empty() {
        return;
    }
    let mut passes: HashMap<&str, Row> = HashMap::new();
    let mut pipes: HashMap<String, Row> = HashMap::new();
    let mut classes: HashMap<&'static str, (f64, u64, u64)> = HashMap::new();
    let mut all = Row::default();
    for &(s, t) in &draws {
        let st = s.stats.unwrap_or_default();
        let pass = s.pass.as_deref().unwrap_or("-");
        let programs = s
            .programs
            .iter()
            .map(|(stage, hash)| format!("{stage} {hash}"))
            .collect::<Vec<_>>()
            .join(" + ");
        for row in [
            passes.entry(pass).or_default(),
            pipes.entry(programs.clone() + "|" + s.raster.as_ref().map_or("", |r| r.state.as_str())).or_default(),
            &mut all,
        ] {
            row.ms += t;
            row.calls += u64::from(s.calls);
            row.stats.add(&st);
            row.raster = row.raster.or(s.raster.as_deref());
            if let Some(d) = s.raster.as_deref().and_then(|r| Depth::parse(&r.state)).filter(|d| d.test)
                && !row.funcs.contains(&d.func)
            {
                row.funcs.push(d.func);
            }
            row.pass = row.pass.or(Some(pass));
            row.pixels = row.pixels.or_else(|| pixels(pass));
            if row.programs.is_empty() {
                row.programs.clone_from(&programs);
            }
        }
        let class = s.raster.as_deref().map_or("no console pixel program", class);
        let e = classes.entry(class).or_default();
        e.0 += t;
        e.1 += st.ps_invocations;
        e.2 += 1;
    }
    let _ = writeln!(o);
    let _ = writeln!(
        o,
        "-- Raster: pipeline statistics of {} draw stretches on the direct queue ({:.3} ms; {:.2} M pixel invocations, \
         {:.2} M primitives out of the clipper, {:.2} M mesh primitives) --",
        draws.len(),
        all.ms,
        m(all.stats.ps_invocations),
        m(all.stats.c_primitives),
        m(all.stats.ms_primitives),
    );
    let _ = writeln!(o, "-- Raster: by early-depth class (why the pixel program runs before or after the depth test) --");
    let _ = writeln!(o, "{:<36} {:>10} {:>12} {:>9}", "class", "total ms", "M px inv", "stretches");
    let mut cl: Vec<_> = classes.into_iter().collect();
    cl.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
    for (name, (t, px, n)) in cl {
        let _ = writeln!(o, "{name:<36} {t:>10.3} {:>12.3} {n:>9}", m(px));
    }
    let _ = writeln!(o);
    let _ = writeln!(o, "-- Raster: top {top} passes by GPU ms (overdraw = pixel invocations / target pixels) --");
    let _ = writeln!(
        o,
        "{:>3} {:>9} {:>6} {:>10} {:>9} {:>10} {:>10} {:<10}  pass",
        "#", "total ms", "draws", "M px inv", "overdraw", "M prims", "M ms-prim", "z funcs"
    );
    let mut ps: Vec<_> = passes.into_values().collect();
    ps.sort_by(|a, b| b.ms.total_cmp(&a.ms));
    for (i, r) in ps.iter().take(top).enumerate() {
        let over = r.pixels.filter(|&p| p > 0).map_or_else(
            || "-".to_owned(),
            |p| format!("{:.2}", r.stats.ps_invocations as f64 / p as f64),
        );
        let funcs = if r.funcs.is_empty() {
            "-".to_owned()
        } else {
            r.funcs.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
        };
        let _ = writeln!(
            o,
            "{:>3} {:>9.3} {:>6} {:>10.3} {:>9} {:>10.3} {:>10.3} {:<10}  {}",
            i + 1,
            r.ms,
            r.calls,
            m(r.stats.ps_invocations),
            over,
            m(r.stats.c_primitives),
            m(r.stats.ms_primitives),
            funcs,
            cut(r.pass.unwrap_or("-"), 60)
        );
    }
    let _ = writeln!(o);
    let _ = writeln!(
        o,
        "-- Raster: top {top} pipelines by GPU ms (ns/px = stretch time per pixel invocation, includes the geometry stage) --"
    );
    let _ = writeln!(
        o,
        "{:>3} {:>9} {:>6} {:>10} {:>8} {:>10} {:<30} {:<18} {:<44}  programs",
        "#", "total ms", "draws", "M px inv", "ns/px", "M prims", "class", "depth", "console DB_SHADER_CONTROL"
    );
    let mut pp: Vec<_> = pipes.into_values().collect();
    pp.sort_by(|a, b| b.ms.total_cmp(&a.ms));
    for (i, r) in pp.iter().take(top).enumerate() {
        let px = r.stats.ps_invocations;
        let ns = if px > 0 { format!("{:.2}", r.ms * 1e6 / px as f64) } else { "-".to_owned() };
        let (class, depth, db) = match r.raster {
            Some(ra) => (
                class(ra),
                Depth::parse(&ra.state).map_or_else(|| "?".to_owned(), |d| d.short())
                    + if ra.stores { " stores" } else { "" },
                ra.db_shader_control.map_or_else(|| "-".to_owned(), db_text),
            ),
            None => ("no console pixel program", "?".to_owned(), "-".to_owned()),
        };
        let _ = writeln!(
            o,
            "{:>3} {:>9.3} {:>6} {:>10.3} {:>8} {:>10.3} {:<30} {:<18} {:<44}  {}",
            i + 1,
            r.ms,
            r.calls,
            m(px),
            ns,
            m(r.stats.c_primitives + r.stats.ms_primitives),
            cut(class, 30),
            cut(&depth, 18),
            cut(&db, 44),
            r.programs
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STATE: &str = "depth true write 1 func 4; stencil false read 0xff write 0x0 front [fail 1 depth-fail 1 pass 1 func 8] back [fail 1 depth-fail 1 pass 1 func 8]; cull 3 front-ccw false; blend false src 2 dst 1 op 1 mask 0xf";

    fn raster(db: u32, stores: bool, state: &str) -> Raster {
        Raster {
            state: state.to_owned(),
            db_shader_control: Some(db),
            stores,
            quad: false,
        }
    }

    #[test]
    fn depth_state_parses_from_the_pipeline_text() {
        let d = Depth::parse(STATE).expect("parses");
        assert_eq!(
            d,
            Depth { test: true, write: true, func: 4, stencil: false, stencil_write: false, bounds: false, blend: false }
        );
        assert_eq!(d.short(), "z1w f4");
    }

    #[test]
    fn classes_follow_the_console_bits_and_the_translation() {
        assert_eq!(class(&raster(1 << 12, true, STATE)), "early: forced");
        assert_eq!(class(&raster(1, false, STATE)), "late: depth export");
        assert_eq!(class(&raster(1 | 2 << 13, false, STATE)), "late: depth export, conservative");
        assert_eq!(class(&raster(0, true, STATE)), "late: stores");
        assert_eq!(class(&raster(KILL_ENABLE, false, STATE)), "driver: kill + writes depth");
        assert_eq!(class(&raster(KILL_ENABLE, false, &STATE.replace("write 1", "write 0"))), "driver: early");
        assert_eq!(class(&raster(0, false, &STATE.replace("depth true", "depth false"))), "no depth test");
    }

    #[test]
    fn target_pixels_come_from_the_pass_name() {
        assert_eq!(pixels("draws 3840x2160, 4 targets and depth"), Some(3840 * 2160));
        assert_eq!(pixels("copy"), None);
    }

    #[test]
    fn render_sums_passes_pipelines_and_classes() {
        use super::super::report::Run;
        let stretch = |ps: &str, px: u64, ticks: u64, r: Raster| Stretch {
            name: format!("draws: ms m + ps {ps}"),
            kind: Some(Kind::Mesh),
            pass: Some("draws 100x100, 1 targets and depth".to_owned()),
            programs: vec![("ms", "m".to_owned()), ("ps", ps.to_owned())],
            calls: 2,
            start: 0,
            end: ticks,
            stats: Some(Stats { ps_invocations: px, ..Default::default() }),
            raster: Some(std::sync::Arc::new(r)),
            ..Default::default()
        };
        let c = Capture {
            runs: vec![Run {
                queue: 0,
                list: "",
                stretches: vec![
                    stretch("a", 20_000, 1000, raster(0, true, STATE)),
                    stretch("b", 5_000, 500, raster(1 << 12, false, STATE)),
                ],
            }],
            hz: [1_000_000, 1_000_000],
            ..Default::default()
        };
        let mut o = String::new();
        render(&mut o, &c, 30);
        assert!(o.contains("late: stores"), "{o}");
        assert!(o.contains("early: forced"), "{o}");
        // 25k invocations on a 10k-pixel target.
        assert!(o.contains("     2.50 "), "{o}");
        // Both draws test with func 4 (less-equal).
        assert!(o.contains(&format!(" {:<10}  draws 100x100", "4")), "{o}");
        // 1 ms over 20k invocations.
        assert!(o.contains("   50.00 "), "{o}");
    }

    #[test]
    fn db_text_names_the_bits() {
        assert_eq!(db_text(1 << 4 | 1 << 6 | 1 << 12), "0x01050 early-then-late kill depth-before-shader");
    }
}
