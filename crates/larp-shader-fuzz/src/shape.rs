//! Coarse per-program shape rows (instruction class counts, wave size,
//! VGPRs) in the column layout of an ISA census TSV, and a comparison of a
//! generated suite's rows with a census's rows for one stage. Counts only.

use larp_shader::gfx10::{self, Encoding};
use larp_shader::native::NativeProgram;

/// Census columns after `hash stage wave64 vgprs`, in order.
pub const COLUMNS: [&str; 16] = [
    "total", "salu", "smem", "valu", "vmem", "ds", "exp", "mul_legacy", "readfirstlane", "saveexec", "cndmask", "branch", "buf_load", "img",
    "s_load", "sched",
];

#[derive(Debug, Clone, Default)]
pub struct Row {
    pub stage: String,
    pub wave64: bool,
    pub vgprs: u64,
    pub k: [u64; 16],
}

/// One program's row, counted like the census does: scheduling ops
/// (`s_waitcnt*`, `s_nop`, `s_inst_prefetch`, `s_clause`, `s_delay*`) go to
/// `sched` only; every other instruction counts in `total` and one class.
pub fn row(p: &NativeProgram) -> Option<Row> {
    let insts = gfx10::decode(&p.code).ok()?;
    let mut k = [0u64; 16];
    for i in &insts {
        let nm = i.name().unwrap_or("?");
        let sched = nm.starts_with("s_waitcnt") || nm == "s_nop" || nm.starts_with("s_inst_prefetch") || nm.starts_with("s_clause") || nm.starts_with("s_delay");
        if sched {
            k[15] += 1;
            continue;
        }
        k[0] += 1;
        match i.encoding {
            Encoding::Sop2 | Encoding::Sopk | Encoding::Sop1 | Encoding::Sopc | Encoding::Sopp => k[1] += 1,
            Encoding::Smem => k[2] += 1,
            Encoding::Vop2 | Encoding::Vop1 | Encoding::Vopc | Encoding::Vop3 | Encoding::Vop3p | Encoding::Vintrp => k[3] += 1,
            Encoding::Ds => k[5] += 1,
            Encoding::Exp => k[6] += 1,
            _ => k[4] += 1,
        }
        let flags = [
            nm.contains("legacy"),
            nm.starts_with("v_readfirstlane"),
            nm.contains("saveexec"),
            nm.starts_with("v_cndmask"),
            nm.starts_with("s_cbranch") || nm == "s_branch",
            nm.starts_with("buffer_load") || nm.starts_with("tbuffer_load") || nm.starts_with("global_load"),
            nm.starts_with("image_"),
            nm.starts_with("s_load") || nm.starts_with("s_buffer_load"),
        ];
        for (j, f) in flags.iter().enumerate() {
            if *f {
                k[7 + j] += 1;
            }
        }
    }
    Some(Row { stage: format!("{:?}", p.stage), wave64: p.wave64, vgprs: p.vgprs as u64, k })
}

/// Rows of a census TSV (header line first).
pub fn read_census(text: &str) -> Vec<Row> {
    text.lines()
        .skip(1)
        .filter_map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            if f.len() < 4 + COLUMNS.len() {
                return None;
            }
            let mut k = [0u64; 16];
            for (j, v) in f[4..4 + COLUMNS.len()].iter().enumerate() {
                k[j] = v.parse().ok()?;
            }
            Some(Row { stage: f[1].to_string(), wave64: f[2] == "1", vgprs: f[3].parse().ok()?, k })
        })
        .collect()
}

fn quantiles(mut v: Vec<u64>) -> [u64; 3] {
    if v.is_empty() {
        return [0; 3];
    }
    v.sort_unstable();
    let q = |x: f64| v[((v.len() - 1) as f64 * x).round() as usize];
    [q(0.1), q(0.5), q(0.9)]
}

/// The summary of one row set: count, wave64 share, VGPR and size
/// quantiles, and each class's share of all counted instructions.
pub struct Summary {
    pub n: usize,
    pub wave64: f64,
    pub vgprs: [u64; 3],
    pub total: [u64; 3],
    /// Per column (1..16): share of the summed `total` (sched: of total + sched).
    pub share: [f64; 16],
}

pub fn summarize(rows: &[&Row]) -> Summary {
    let n = rows.len();
    let sum = |j: usize| rows.iter().map(|r| r.k[j]).sum::<u64>() as f64;
    let total = sum(0).max(1.0);
    let mut share = [0f64; 16];
    for (j, s) in share.iter_mut().enumerate().skip(1) {
        *s = if j == 15 { sum(15) / (total + sum(15)) } else { sum(j) / total };
    }
    Summary {
        n,
        wave64: rows.iter().filter(|r| r.wave64).count() as f64 / n.max(1) as f64,
        vgprs: quantiles(rows.iter().map(|r| r.vgprs).collect()),
        total: quantiles(rows.iter().map(|r| r.k[0]).collect()),
        share,
    }
}

/// A text table: census vs suite for one stage, with each class share's
/// ratio (suite / census).
pub fn compare(census: &[Row], suite: &[Row], stage: &str) -> String {
    let c: Vec<&Row> = census.iter().filter(|r| r.stage.eq_ignore_ascii_case(stage)).collect();
    let s: Vec<&Row> = suite.iter().filter(|r| r.stage.eq_ignore_ascii_case(stage)).collect();
    let (a, b) = (summarize(&c), summarize(&s));
    let mut o = format!("== shape vs census ({stage}): census {} programs, suite {}\n", a.n, b.n);
    o += &format!("wave64          {:6.1}%  {:6.1}%\n", 100.0 * a.wave64, 100.0 * b.wave64);
    o += &format!("vgprs p10/50/90 {:?}  {:?}\n", a.vgprs, b.vgprs);
    o += &format!("insts p10/50/90 {:?}  {:?}\n", a.total, b.total);
    for j in 1..16 {
        let r = if a.share[j] > 0.0 { format!("{:.2}x", b.share[j] / a.share[j]) } else { "-".into() };
        o += &format!("{:15} {:6.2}%  {:6.2}%  {r}\n", COLUMNS[j], 100.0 * a.share[j], 100.0 * b.share[j]);
    }
    o
}
