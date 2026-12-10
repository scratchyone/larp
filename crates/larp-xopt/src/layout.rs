//! The order hot functions are laid out in: Pettis-Hansen style call-chain
//! clustering (C3, as in hfsort): functions are taken hottest first, each
//! appended to the cluster of its heaviest caller while the cluster stays
//! within a page budget; clusters are then laid out densest first.

use std::collections::HashMap;

use anyhow::{Context, Result, bail};

use crate::analyze::Analysis;

/// A sampled profile of one image, in RVAs. Text, one record per line:
/// `f <function> <samples>`, `e <caller function> <callee function> <samples>` and
/// `b <code address> <samples>`
/// (hex RVAs, `#` comments), as `tools/cpusample/cpusample.py profile` writes it.
pub struct Profile {
    pub functions: HashMap<u32, u64>,
    /// (caller function, callee function) -> samples
    pub edges: HashMap<(u32, u32), u64>,
    /// Samples by code address (sampled instructions, and call sites on sampled stacks).
    pub heat: std::collections::BTreeMap<u32, u64>,
}

fn hex(s: &str) -> Result<u32> {
    u32::from_str_radix(s.trim_start_matches("0x"), 16).with_context(|| s.to_string())
}

impl Profile {
    pub fn parse(text: &str) -> Result<Profile> {
        let mut functions = HashMap::new();
        let mut edges = HashMap::new();
        let mut heat = std::collections::BTreeMap::new();
        for line in text.lines() {
            let l = line.split('#').next().unwrap_or("").trim();
            let w: Vec<&str> = l.split_whitespace().collect();
            match w.as_slice() {
                [] => {}
                ["f", f, n] => *functions.entry(hex(f)?).or_insert(0) += n.parse::<u64>()?,
                ["b", a, n] => *heat.entry(hex(a)?).or_insert(0) += n.parse::<u64>()?,
                ["e", a, b, n] => *edges.entry((hex(a)?, hex(b)?)).or_insert(0) += n.parse::<u64>()?,
                _ => bail!("bad profile line: {line}"),
            }
        }
        Ok(Profile { functions, edges, heat })
    }

    pub fn read(path: &str) -> Result<Profile> {
        Profile::parse(&std::fs::read_to_string(path).with_context(|| path.to_string())?)
    }

    pub fn samples(&self, f: u32) -> u64 {
        self.functions.get(&f).copied().unwrap_or(0)
    }
}

const CLUSTER_BYTES: u32 = 1 << 20;

pub fn order(an: &Analysis, prof: &Profile) -> Vec<u32> {
    let size = |f: u32| an.by_begin.get(&f).map_or(0, |&k| an.funcs[k].rf.end - an.funcs[k].rf.begin);
    let movable = |f: u32| an.by_begin.get(&f).is_some_and(|&k| an.funcs[k].pin.is_none());
    // Hotness counts a function's own samples and, so that callers that are only on the stack
    // still group, its share as a caller.
    let mut heat: HashMap<u32, u64> = HashMap::new();
    for (&f, &n) in &prof.functions {
        *heat.entry(f).or_insert(0) += n;
    }
    for (&(caller, _), &n) in &prof.edges {
        *heat.entry(caller).or_insert(0) += n / 4 + 1;
    }
    let mut hot: Vec<u32> = heat.keys().copied().filter(|&f| movable(f)).collect();
    hot.sort_by_key(|f| (std::cmp::Reverse(heat[f]), *f));
    let mut callers: HashMap<u32, Vec<(u32, u64)>> = HashMap::new();
    for (&(a, b), &n) in &prof.edges {
        if a != b {
            callers.entry(b).or_default().push((a, n));
        }
    }
    let mut cluster_of: HashMap<u32, usize> = HashMap::new();
    let mut clusters: Vec<(Vec<u32>, u32, u64)> = Vec::new(); // members, bytes, heat
    for &f in &hot {
        let id = clusters.len();
        clusters.push((vec![f], size(f), heat[&f]));
        cluster_of.insert(f, id);
    }
    for &f in &hot {
        let Some(cs) = callers.get(&f) else { continue };
        let Some(&(best, _)) = cs.iter().filter(|(c, _)| cluster_of.contains_key(c)).max_by_key(|(c, n)| (*n, std::cmp::Reverse(*c))) else {
            continue;
        };
        let (cf, cc) = (cluster_of[&f], cluster_of[&best]);
        if cf == cc || clusters[cf].1 + clusters[cc].1 > CLUSTER_BYTES {
            continue;
        }
        let moved = std::mem::take(&mut clusters[cf].0);
        let (b, h) = (clusters[cf].1, clusters[cf].2);
        clusters[cf].1 = 0;
        clusters[cf].2 = 0;
        for &m in &moved {
            cluster_of.insert(m, cc);
        }
        clusters[cc].0.extend(moved);
        clusters[cc].1 += b;
        clusters[cc].2 += h;
    }
    let mut live: Vec<&(Vec<u32>, u32, u64)> = clusters.iter().filter(|c| !c.0.is_empty()).collect();
    live.sort_by(|a, b| {
        let da = a.2 as f64 / a.1.max(1) as f64;
        let db = b.2 as f64 / b.1.max(1) as f64;
        db.partial_cmp(&da).unwrap().then(a.0[0].cmp(&b.0[0]))
    });
    live.into_iter().flat_map(|c| c.0.iter().copied()).collect()
}
