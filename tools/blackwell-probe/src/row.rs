//! One shader's result, the occupancy columns derived from it, and the
//! mapping from driver statistic names to those columns.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::occupancy::{Launch, SM_120};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Row {
    /// Path relative to the input root (the key that pairs before/after).
    pub file: String,
    pub stage: String,
    pub threads: Option<[u32; 3]>,
    pub groupshared_bytes: Option<u32>,
    pub regs: Option<u32>,
    /// Where `regs` came from: `driver` (measured) or `given` (an estimate input).
    pub regs_source: String,
    /// Local-memory (spill/stack) bytes per thread, as the driver reports them.
    pub spill_bytes: Option<u64>,
    pub stack_bytes: Option<u64>,
    pub driver_shared_bytes: Option<u64>,
    pub binary_bytes: Option<u64>,
    pub sass_instructions: Option<u64>,
    /// `driver statistic <name>` or `counted in IR <name>`.
    pub sass_source: Option<String>,
    pub subgroup_size: Option<u32>,
    pub warps_per_sm: Option<u32>,
    pub blocks_per_sm: Option<u32>,
    pub occupancy_pct: Option<f64>,
    pub limiter: Option<String>,
    /// Registers to cut for the next occupancy step, and the warps it gives.
    pub next_step: Option<(u32, u32)>,
    /// Registers that can be added before occupancy drops.
    pub regs_headroom: Option<u32>,
    pub pipeline: Option<String>,
    pub compile_ms: Option<f64>,
    /// Every statistic the driver returned, verbatim.
    pub stats: BTreeMap<String, serde_json::Value>,
    pub notes: Vec<String>,
    pub error: Option<String>,
}

impl Row {
    pub fn group_threads(&self) -> Option<u32> {
        self.threads.map(|t| t[0] * t[1] * t[2])
    }

    /// Fill the occupancy columns from `regs`, the group shape and its shared memory.
    pub fn derive_occupancy(&mut self) {
        let Some(regs) = self.regs else { return };
        let grouped = matches!(self.stage.as_str(), "cs" | "ms" | "as");
        let threads = if grouped { self.group_threads() } else { None };
        if grouped && threads.is_none() {
            self.notes
                .push("no thread-group size known: occupancy modelled per warp".into());
        }
        let smem = self
            .driver_shared_bytes
            .filter(|&b| b < (1 << 20))
            .map(|b| b as u32)
            .or(self.groupshared_bytes)
            .unwrap_or(0);
        let l = Launch {
            regs,
            threads,
            smem,
        };
        let o = SM_120.occupancy(l);
        self.warps_per_sm = Some(o.warps_per_sm);
        self.blocks_per_sm = o.blocks_per_sm;
        self.occupancy_pct = Some((o.percent(&SM_120) * 10.0).round() / 10.0);
        self.limiter = Some(o.limiter.as_str().into());
        self.next_step = SM_120.regs_to_next_step(l);
        self.regs_headroom = Some(SM_120.regs_headroom(l));
    }
}

#[cfg_attr(not(feature = "probe"), allow(dead_code))]
fn as_u64(v: &serde_json::Value) -> Option<u64> {
    v.as_u64()
        .or_else(|| v.as_i64().and_then(|i| u64::try_from(i).ok()))
        .or_else(|| v.as_f64().map(|f| f as u64))
}

/// Map driver statistic names onto the row's columns. Names are the
/// driver's own; NVIDIA reports "Register Count" (llama.cpp relies on it),
/// and the rest are matched loosely and kept verbatim in `stats`.
#[cfg_attr(not(feature = "probe"), allow(dead_code))]
pub fn apply_stats(row: &mut Row, stats: &[(String, serde_json::Value)]) {
    let find = |pred: &dyn Fn(&str) -> bool| {
        stats
            .iter()
            .find(|(n, _)| pred(&n.to_lowercase()))
            .and_then(|(n, v)| as_u64(v).map(|x| (n.clone(), x)))
    };
    let regs = find(&|n| n == "register count" || n == "registers")
        .or_else(|| {
            find(&|n| {
                n.contains("register")
                    && !n.contains("uniform")
                    && !n.contains("predicate")
                    && !n.contains("spill")
                    && !n.contains("barrier")
            })
        })
        .or_else(|| find(&|n| n == "vgprs"));
    if let Some((_, r)) = regs {
        row.regs = Some(r as u32);
        row.regs_source = "driver".into();
    }
    // Bytes only: "Spilled VGPRs" style counts are registers, not memory.
    let spill = find(&|n| n.contains("local memory"))
        .or_else(|| find(&|n| n.contains("scratch") && (n.contains("size") || n.contains("byte"))))
        .or_else(|| find(&|n| n.contains("spill") && (n.contains("size") || n.contains("byte"))));
    if let Some((name, v)) = spill {
        if v >= 1 << 32 {
            row.notes.push(format!(
                "driver reported {name} = {v:#x}, not a plausible per-thread size (known NVIDIA reporting bug); left blank"
            ));
        } else {
            row.spill_bytes = Some(v);
        }
    }
    if let Some((_, v)) = find(&|n| n.contains("stack")) {
        row.stack_bytes = Some(v);
    }
    if let Some((_, v)) = find(&|n| n.contains("shared memory") || n == "lds size") {
        row.driver_shared_bytes = Some(v);
    }
    if let Some((_, v)) = find(&|n| n.contains("binary size") || n.contains("code size")) {
        row.binary_bytes = Some(v);
    }
    if let Some((name, v)) = find(&|n| n.contains("instruction") && !n.contains("per ")) {
        row.sass_instructions = Some(v);
        row.sass_source = Some(format!("driver statistic \"{name}\""));
    }
    for (n, v) in stats {
        row.stats.insert(n.clone(), v.clone());
    }
}

/// Count machine instructions in a textual disassembly: lines that start
/// (after an optional `/*0040*/` address and `@P0` predicate) with an
/// upper-case mnemonic. NOPs are left out.
#[cfg_attr(not(feature = "probe"), allow(dead_code))]
pub fn count_instructions(text: &str) -> u64 {
    let mut n = 0;
    for line in text.lines() {
        let mut t = line.trim();
        if t.is_empty() || t.starts_with("//") || t.starts_with('.') || t.ends_with(':') {
            continue;
        }
        if let Some(rest) = t.strip_prefix("/*") {
            let Some(end) = rest.find("*/") else { continue };
            if !rest[..end].chars().all(|c| c.is_ascii_hexdigit()) {
                continue;
            }
            t = rest[end + 2..].trim_start();
        }
        if t.starts_with('{') {
            t = t[1..].trim_start();
        }
        if let Some(rest) = t.strip_prefix('@') {
            t = rest
                .trim_start_matches(|c: char| c == '!' || c.is_ascii_alphanumeric())
                .trim_start();
        }
        let mnemonic: String = t
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '.' || *c == '_')
            .collect();
        let Some(first) = mnemonic.chars().next() else {
            continue;
        };
        if !first.is_ascii_uppercase() || mnemonic.chars().any(|c| c.is_ascii_lowercase()) {
            continue;
        }
        if mnemonic == "NOP" {
            continue;
        }
        n += 1;
    }
    n
}

/// Every `.dxil` under `root` (or `root` itself), sorted, with its key.
pub fn collect(root: &Path) -> Result<Vec<(String, PathBuf)>, String> {
    if root.is_file() {
        let name = root
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        return Ok(vec![(name, root.to_path_buf())]);
    }
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let rd = std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p
                .extension()
                .is_some_and(|x| x.eq_ignore_ascii_case("dxil"))
            {
                let key = p
                    .strip_prefix(root)
                    .unwrap_or(&p)
                    .to_string_lossy()
                    .replace('\\', "/");
                out.push((key, p));
            }
        }
    }
    out.sort();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn nvidia_style_stats() {
        let mut r = Row {
            stage: "ps".into(),
            ..Default::default()
        };
        let stats = vec![
            ("Register Count".to_string(), json!(150u64)),
            ("Binary Size".to_string(), json!(9216u64)),
            ("Local Memory Size".to_string(), json!(0x10_0000_0000u64)),
        ];
        apply_stats(&mut r, &stats);
        assert_eq!(r.regs, Some(150));
        assert_eq!(r.binary_bytes, Some(9216));
        assert_eq!(r.spill_bytes, None);
        assert_eq!(r.notes.len(), 1);
        r.derive_occupancy();
        assert_eq!(r.warps_per_sm, Some(12));
        assert_eq!(r.occupancy_pct, Some(25.0));
        assert_eq!(r.next_step, Some((22, 16)));
    }

    #[test]
    fn radv_style_stats() {
        let mut r = Row {
            stage: "ps".into(),
            ..Default::default()
        };
        let stats = vec![
            ("Instructions".to_string(), json!(8982u64)),
            ("SGPRs".to_string(), json!(128u64)),
            ("Spilled SGPRs".to_string(), json!(41u64)),
            ("Spilled VGPRs".to_string(), json!(0u64)),
            ("VGPRs".to_string(), json!(192u64)),
        ];
        apply_stats(&mut r, &stats);
        assert_eq!(r.regs, Some(192));
        assert_eq!(r.spill_bytes, None);
        assert_eq!(r.sass_instructions, Some(8982));
        apply_stats(&mut r, &[("Scratch size".into(), json!(256u64))]);
        assert_eq!(r.spill_bytes, Some(256));
    }

    #[test]
    fn plausible_local_memory_is_kept() {
        let mut r = Row {
            stage: "cs".into(),
            threads: Some([64, 1, 1]),
            ..Default::default()
        };
        apply_stats(
            &mut r,
            &[
                ("Register Count".into(), json!(255)),
                ("Local Memory Size".into(), json!(48)),
            ],
        );
        assert_eq!(r.spill_bytes, Some(48));
        r.derive_occupancy();
        assert_eq!(r.warps_per_sm, Some(8));
        assert_eq!(r.blocks_per_sm, Some(4));
    }

    #[test]
    fn counts_sass_lines() {
        let sass = "
        .text.main:
        /*0000*/                   MOV R1, c[0x0][0x28] ;
        /*0010*/              @!PT LDS RZ, [RZ] ;
        /*0020*/                   S2R R0, SR_TID.X ;
        /*0030*/               @P0 EXIT ;
        /*0040*/                   NOP ;
        .L_x_1:
        /*0050*/                   BRA `(.L_x_1) ;
        // comment
        ";
        assert_eq!(count_instructions(sass), 5);
        assert_eq!(
            count_instructions("define void @main() {\n  ret void\n}"),
            0
        );
    }
}
