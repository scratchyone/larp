//! JSON report and the Markdown tables.

use std::collections::BTreeMap;
use std::fmt::Write;

use serde::{Deserialize, Serialize};

use crate::occupancy::SM_120;
use crate::row::Row;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Meta {
    pub tool: String,
    pub mode: String,
    pub arch_model: String,
    pub device: Option<String>,
    pub vendor_id: Option<u32>,
    pub device_id: Option<u32>,
    pub driver: Option<String>,
    pub vulkan_api: Option<String>,
    pub robust_buffer_access: Option<bool>,
    pub method: String,
    pub inputs: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Report {
    pub meta: Meta,
    /// Single run: `rows`. Before/after: `rows` is "before", `after` the other.
    pub rows: Vec<Row>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<Vec<Row>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deltas: Option<Vec<Delta>>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Delta {
    pub file: String,
    pub stage: String,
    pub regs: (Option<u32>, Option<u32>),
    pub spill_bytes: (Option<u64>, Option<u64>),
    pub sass_instructions: (Option<u64>, Option<u64>),
    pub warps_per_sm: (Option<u32>, Option<u32>),
    pub occupancy_pct: (Option<f64>, Option<f64>),
    pub verdict: String,
}

pub fn pair(before: &[Row], after: &[Row]) -> Vec<Delta> {
    let a: BTreeMap<&str, &Row> = after.iter().map(|r| (r.file.as_str(), r)).collect();
    let mut out = Vec::new();
    for b in before {
        let Some(a) = a.get(b.file.as_str()) else {
            continue;
        };
        let verdict = match (b.warps_per_sm, a.warps_per_sm, b.regs, a.regs) {
            (Some(x), Some(y), _, _) if y > x => "occupancy up",
            (Some(x), Some(y), _, _) if y < x => "occupancy down",
            (_, _, Some(x), Some(y)) if y < x => "fewer registers, same occupancy",
            (_, _, Some(x), Some(y)) if y > x => "more registers, same occupancy",
            (_, _, Some(_), Some(_)) => "same",
            _ => "not measured",
        };
        out.push(Delta {
            file: b.file.clone(),
            stage: b.stage.clone(),
            regs: (b.regs, a.regs),
            spill_bytes: (b.spill_bytes, a.spill_bytes),
            sass_instructions: (b.sass_instructions, a.sass_instructions),
            warps_per_sm: (b.warps_per_sm, a.warps_per_sm),
            occupancy_pct: (b.occupancy_pct, a.occupancy_pct),
            verdict: verdict.into(),
        });
    }
    out
}

fn opt<T: std::fmt::Display>(v: Option<T>) -> String {
    v.map_or("–".into(), |x| x.to_string())
}

fn group(r: &Row) -> String {
    match (r.stage.as_str(), r.threads) {
        ("cs" | "ms" | "as", Some(t)) => format!("{}×{}×{}", t[0], t[1], t[2]),
        _ => "–".into(),
    }
}

fn step(r: &Row) -> String {
    match r.next_step {
        Some((cut, warps)) => format!("−{cut} regs → {warps} warps"),
        None => "–".into(),
    }
}

fn arrow<T: Copy + PartialOrd + std::fmt::Display + Into<f64>>(
    p: (Option<T>, Option<T>),
) -> String {
    match p {
        (Some(a), Some(b)) => {
            let d = b.into() - a.into();
            if d == 0.0 {
                format!("{a}")
            } else {
                format!(
                    "{a} → {b} ({}{})",
                    if d > 0.0 { "+" } else { "−" },
                    fmt_num(d.abs())
                )
            }
        }
        (a, b) => format!("{} → {}", opt(a), opt(b)),
    }
}

fn fmt_num(x: f64) -> String {
    if x.fract() == 0.0 {
        format!("{}", x as i64)
    } else {
        format!("{x:.1}")
    }
}

fn header(out: &mut String, m: &Meta) {
    let _ = writeln!(out, "# Blackwell register / occupancy probe\n");
    if let Some(d) = &m.device {
        let _ = writeln!(
            out,
            "- **Device:** {d} (driver {}, Vulkan {})",
            m.driver.as_deref().unwrap_or("?"),
            m.vulkan_api.as_deref().unwrap_or("?")
        );
    }
    let _ = writeln!(out, "- **Method:** {}", m.method);
    if let Some(r) = m.robust_buffer_access {
        let _ = writeln!(
            out,
            "- **Buffer robustness:** {}",
            if r { "on (D3D12 semantics)" } else { "off" }
        );
    }
    let _ = writeln!(
        out,
        "- **Occupancy model:** {}: 64K registers/SM in 4 partitions, 256-register warp allocation, 48 warps/SM, 24 blocks/SM, 100 KB shared memory/SM.\n",
        SM_120.name
    );
}

pub fn markdown(rep: &Report) -> String {
    let mut out = String::new();
    header(&mut out, &rep.meta);
    if let (Some(after), Some(deltas)) = (&rep.after, &rep.deltas) {
        let up = deltas
            .iter()
            .filter(|d| d.verdict == "occupancy up")
            .count();
        let down = deltas
            .iter()
            .filter(|d| d.verdict == "occupancy down")
            .count();
        let fewer = deltas
            .iter()
            .filter(|d| d.verdict.starts_with("fewer"))
            .count();
        let more = deltas
            .iter()
            .filter(|d| d.verdict.starts_with("more"))
            .count();
        let _ = writeln!(
            out,
            "**{} shader{} paired** ({} before, {} after): occupancy up on {up}, down on {down}; fewer registers at the same occupancy on {fewer}, more on {more}.\n",
            deltas.len(),
            if deltas.len() == 1 { "" } else { "s" },
            rep.rows.len(),
            after.len()
        );
        let _ = writeln!(
            out,
            "| Shader | Stage | Regs/thread | Spill B | SASS insts | Warps/SM | Occupancy % | Verdict |"
        );
        let _ = writeln!(out, "|---|---|---|---|---|---|---|---|");
        for d in deltas {
            let _ = writeln!(
                out,
                "| `{}` | {} | {} | {} | {} | {} | {} | {} |",
                d.file,
                d.stage,
                arrow((d.regs.0, d.regs.1)),
                arrow((
                    d.spill_bytes.0.map(|x| x as u32),
                    d.spill_bytes.1.map(|x| x as u32)
                )),
                arrow((
                    d.sass_instructions.0.map(|x| x as u32),
                    d.sass_instructions.1.map(|x| x as u32)
                )),
                arrow((d.warps_per_sm.0, d.warps_per_sm.1)),
                arrow(d.occupancy_pct),
                d.verdict
            );
        }
        let errors: Vec<&Row> = rep
            .rows
            .iter()
            .chain(after.iter())
            .filter(|r| r.error.is_some())
            .collect();
        errors_section(&mut out, &errors);
        return out;
    }
    let _ = writeln!(
        out,
        "| Shader | Stage | Group | Regs/thread | Spill B | SASS insts | Warps/SM | Occupancy % | Limiter | Next step |"
    );
    let _ = writeln!(out, "|---|---|---|---|---|---|---|---|---|---|");
    for r in rep.rows.iter().filter(|r| r.error.is_none()) {
        let _ = writeln!(
            out,
            "| `{}` | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            r.file,
            r.stage,
            group(r),
            opt(r.regs),
            opt(r.spill_bytes),
            opt(r.sass_instructions),
            opt(r.warps_per_sm),
            opt(r.occupancy_pct),
            r.limiter.as_deref().unwrap_or("–"),
            step(r)
        );
    }
    let errors: Vec<&Row> = rep.rows.iter().filter(|r| r.error.is_some()).collect();
    errors_section(&mut out, &errors);
    out
}

fn errors_section(out: &mut String, errors: &[&Row]) {
    if errors.is_empty() {
        return;
    }
    let _ = writeln!(out, "\n**Not measured ({}):**\n", errors.len());
    for r in errors {
        let _ = writeln!(
            out,
            "- `{}`: {}",
            r.file,
            r.error
                .as_deref()
                .unwrap_or("")
                .lines()
                .next()
                .unwrap_or("")
        );
    }
}

pub fn cliffs_markdown(threads: Option<u32>, smem: u32) -> String {
    let mut out = String::new();
    let shape = threads.map_or("per warp (vertex/pixel work)".to_string(), |t| {
        format!("{t}-thread groups")
    });
    let _ = writeln!(
        out,
        "# {} occupancy steps, {shape}, {smem} B group-shared\n",
        SM_120.name
    );
    let _ = writeln!(
        out,
        "| Regs/thread | Warps/SM | Occupancy % | Blocks/SM | Limiter |"
    );
    let _ = writeln!(out, "|---|---|---|---|---|");
    let mut lo = 1;
    for (hi, warps) in SM_120.cliffs(threads, smem) {
        let o = SM_120.occupancy(crate::occupancy::Launch {
            regs: hi,
            threads,
            smem,
        });
        let _ = writeln!(
            out,
            "| {lo}–{hi} | {warps} | {:.1} | {} | {} |",
            o.percent(&SM_120),
            opt(o.blocks_per_sm),
            o.limiter.as_str()
        );
        lo = hi + 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(file: &str, regs: u32) -> Row {
        let mut r = Row {
            file: file.into(),
            stage: "ps".into(),
            regs: Some(regs),
            ..Default::default()
        };
        r.derive_occupancy();
        r
    }

    #[test]
    fn pairs_and_verdicts() {
        let before = vec![
            row("a.dxil", 150),
            row("b.dxil", 96),
            row("c.dxil", 64),
            row("only-before.dxil", 10),
        ];
        let after = vec![row("a.dxil", 128), row("b.dxil", 90), row("c.dxil", 72)];
        let d = pair(&before, &after);
        assert_eq!(d.len(), 3);
        assert_eq!(d[0].verdict, "occupancy up");
        assert_eq!(d[0].warps_per_sm, (Some(12), Some(16)));
        assert_eq!(d[1].verdict, "fewer registers, same occupancy");
        assert_eq!(d[2].verdict, "occupancy down");
        let rep = Report {
            rows: before,
            after: Some(after),
            deltas: Some(d),
            ..Default::default()
        };
        let md = markdown(&rep);
        assert!(md.contains("| `a.dxil` | ps | 150 → 128 (−22) |"), "{md}");
        assert!(md.contains("occupancy up on 1, down on 1"));
    }

    #[test]
    fn cliff_table_renders() {
        let md = cliffs_markdown(None, 0);
        assert!(md.contains("| 1–40 | 48 | 100.0 |"));
        assert!(md.contains("| 169–255 | 8 | 16.7 |"));
    }
}
