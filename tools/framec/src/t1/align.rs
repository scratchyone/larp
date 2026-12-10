// SPDX-License-Identifier: GPL-3.0-or-later
//! Aligns the work commands of a frame with those of an earlier frame.
//!
//! Three key levels, matched coarse-to-fine inside each gap the finer level
//! leaves (anchors first, so one inserted or dropped draw shifts nothing
//! around it): exact (kind, programs, shape, target/depth addresses, root
//! constants, read and write spans), mid (kind, programs, shape, target/depth
//! sizes), coarse (kind, programs, target/depth sizes). Targets enter the
//! coarser keys by size, not address, so ping-pong resources that swap
//! addresses every frame still align by role. Each level is a Myers diff
//! (after stripping the common prefix and suffix); past `max_d` edits it
//! falls back to unique-key anchors (patience) and diffs inside their gaps.

use crate::fnv::Fnv;
use crate::ir::Node;
use std::collections::HashMap;

pub const LEVELS: usize = 3;

fn sz(s: (u64, u64)) -> u64 {
    s.1 - s.0
}

/// `[exact, mid, coarse]` keys of a node.
pub fn keys(n: &Node) -> [u64; 3] {
    let mut c = Fnv::new();
    c.str(&n.kind);
    for p in &n.progs {
        c.str(p);
    }
    c.u64(n.rt.len() as u64);
    for &s in &n.rt {
        c.u64(sz(s));
    }
    c.u64(n.ds.map(sz).unwrap_or(u64::MAX));
    let coarse = c.finish();
    let mut m = Fnv::new();
    m.u64(coarse);
    m.str(&n.shape);
    let mid = m.finish();
    let mut e = Fnv::new();
    e.u64(mid);
    for &(a, b) in n.rt.iter().chain(n.ds.iter()) {
        e.u64(a);
        e.u64(b);
    }
    e.str(n.rc.as_deref().unwrap_or(""));
    e.u64(n.r.len() as u64);
    for &(a, b) in &n.r {
        e.u64(a);
        e.u64(b);
    }
    e.u64(n.w.len() as u64);
    for &(a, b) in &n.w {
        e.u64(a);
        e.u64(b);
    }
    [e.finish(), mid, coarse]
}

/// Matched index pairs of a longest common subsequence (Myers), or `None` past `max_d` edits.
fn myers(a: &[u64], b: &[u64], max_d: usize) -> Option<Vec<(usize, usize)>> {
    let (n, m) = (a.len() as isize, b.len() as isize);
    let max = (n + m) as usize;
    let lim = max.min(max_d);
    let off = lim as isize + 1;
    let mut v = vec![0isize; 2 * lim + 3];
    let mut trace: Vec<Vec<isize>> = Vec::new();
    for d in 0..=lim as isize {
        for k in (-d..=d).step_by(2) {
            let mut x =
                if k == -d || (k != d && v[(off + k - 1) as usize] < v[(off + k + 1) as usize]) {
                    v[(off + k + 1) as usize]
                } else {
                    v[(off + k - 1) as usize] + 1
                };
            let mut y = x - k;
            while x < n && y < m && a[x as usize] == b[y as usize] {
                x += 1;
                y += 1;
            }
            v[(off + k) as usize] = x;
            if x >= n && y >= m {
                trace.push(v.clone());
                return Some(backtrack(&trace, off, n, m));
            }
        }
        trace.push(v.clone());
    }
    None
}

fn backtrack(trace: &[Vec<isize>], off: isize, n: isize, m: isize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let (mut x, mut y) = (n, m);
    for d in (1..trace.len() as isize).rev() {
        let v = &trace[(d - 1) as usize];
        let k = x - y;
        let pk = if k == -d || (k != d && v[(off + k - 1) as usize] < v[(off + k + 1) as usize]) {
            k + 1
        } else {
            k - 1
        };
        let px = v[(off + pk) as usize];
        let py = px - pk;
        while x > px && y > py {
            out.push(((x - 1) as usize, (y - 1) as usize));
            x -= 1;
            y -= 1;
        }
        x = px;
        y = py;
    }
    while x > 0 && y > 0 {
        out.push(((x - 1) as usize, (y - 1) as usize));
        x -= 1;
        y -= 1;
    }
    out.reverse();
    out
}

/// Unique-in-both anchors in increasing order on both sides (longest increasing run).
fn patience(a: &[u64], b: &[u64]) -> Vec<(usize, usize)> {
    let mut ca: HashMap<u64, (usize, usize)> = HashMap::new();
    for (i, &x) in a.iter().enumerate() {
        let e = ca.entry(x).or_insert((0, i));
        e.0 += 1;
    }
    let mut cb: HashMap<u64, (usize, usize)> = HashMap::new();
    for (j, &x) in b.iter().enumerate() {
        let e = cb.entry(x).or_insert((0, j));
        e.0 += 1;
    }
    let mut pairs: Vec<(usize, usize)> = cb
        .iter()
        .filter(|(_, v)| v.0 == 1)
        .filter_map(|(x, v)| ca.get(x).filter(|a| a.0 == 1).map(|a| (a.1, v.1)))
        .collect();
    pairs.sort_by_key(|p| p.1);
    // longest increasing subsequence on i
    let mut tails: Vec<usize> = Vec::new();
    let mut prev = vec![usize::MAX; pairs.len()];
    for (idx, &(i, _)) in pairs.iter().enumerate() {
        let pos = tails.partition_point(|&t| pairs[t].0 < i);
        if pos > 0 {
            prev[idx] = tails[pos - 1];
        }
        if pos == tails.len() {
            tails.push(idx);
        } else {
            tails[pos] = idx;
        }
    }
    let mut out = Vec::new();
    let mut cur = tails.last().copied();
    while let Some(c) = cur {
        out.push(pairs[c]);
        cur = if prev[c] == usize::MAX {
            None
        } else {
            Some(prev[c])
        };
    }
    out.reverse();
    out
}

/// LCS pairs of a and b (prefix/suffix stripped, Myers, patience fallback).
pub fn diff(a: &[u64], b: &[u64], max_d: usize) -> Vec<(usize, usize)> {
    let mut pre = 0;
    while pre < a.len() && pre < b.len() && a[pre] == b[pre] {
        pre += 1;
    }
    let mut suf = 0;
    while suf < a.len() - pre && suf < b.len() - pre && a[a.len() - 1 - suf] == b[b.len() - 1 - suf]
    {
        suf += 1;
    }
    let (ma, mb) = (&a[pre..a.len() - suf], &b[pre..b.len() - suf]);
    let mut out: Vec<(usize, usize)> = (0..pre).map(|i| (i, i)).collect();
    if !ma.is_empty() && !mb.is_empty() {
        let mid = match myers(ma, mb, max_d) {
            Some(p) => p,
            None => {
                let anchors = patience(ma, mb);
                if anchors.is_empty() {
                    Vec::new()
                } else {
                    let mut p = Vec::new();
                    let (mut ia, mut ib) = (0, 0);
                    for &(i, j) in anchors.iter().chain(std::iter::once(&(ma.len(), mb.len()))) {
                        if i > ia && j > ib {
                            for (x, y) in diff(&ma[ia..i], &mb[ib..j], max_d) {
                                p.push((ia + x, ib + y));
                            }
                        }
                        if i < ma.len() {
                            p.push((i, j));
                        }
                        ia = i + 1;
                        ib = j + 1;
                    }
                    p
                }
            }
        };
        out.extend(mid.into_iter().map(|(i, j)| (pre + i, pre + j)));
    }
    let (la, lb) = (a.len(), b.len());
    out.extend((0..suf).rev().map(|s| (la - 1 - s, lb - 1 - s)));
    out
}

fn level(
    a: &[[u64; 3]],
    b: &[[u64; 3]],
    ra: (usize, usize),
    rb: (usize, usize),
    lv: usize,
    max_d: usize,
    out: &mut [Option<u32>],
) {
    if ra.0 >= ra.1 || rb.0 >= rb.1 || lv >= LEVELS {
        return;
    }
    let ka: Vec<u64> = a[ra.0..ra.1].iter().map(|k| k[lv]).collect();
    let kb: Vec<u64> = b[rb.0..rb.1].iter().map(|k| k[lv]).collect();
    let (mut pa, mut pb) = (ra.0, rb.0);
    for (i, j) in diff(&ka, &kb, max_d)
        .into_iter()
        .chain(std::iter::once((ra.1 - ra.0, rb.1 - rb.0)))
    {
        let (ga, gb) = (ra.0 + i, rb.0 + j);
        level(a, b, (pa, ga), (pb, gb), lv + 1, max_d, out);
        if ga < ra.1 {
            out[gb] = Some(ga as u32);
        }
        pa = ga + 1;
        pb = gb + 1;
    }
}

/// `m[j]` = index in `prev` aligned with `cur[j]`.
pub fn align(prev: &[[u64; 3]], cur: &[[u64; 3]], max_d: usize) -> Vec<Option<u32>> {
    let mut out = vec![None; cur.len()];
    level(
        prev,
        cur,
        (0, prev.len()),
        (0, cur.len()),
        0,
        max_d,
        &mut out,
    );
    out
}

#[derive(Clone, Debug, Default)]
pub struct Quality {
    pub nodes: usize,
    pub prev_nodes: usize,
    pub matched: usize,
    pub exact: usize,
    pub unmatched_runs: usize,
    pub worst_list_frac: f64,
}

pub fn quality(prev: &[[u64; 3]], cur: &[[u64; 3]], lists: &[u64], m: &[Option<u32>]) -> Quality {
    let mut q = Quality {
        nodes: cur.len(),
        prev_nodes: prev.len(),
        worst_list_frac: 1.0,
        ..Default::default()
    };
    let mut inside = false;
    let mut per_list: HashMap<u64, (usize, usize)> = HashMap::new();
    for (j, a) in m.iter().enumerate() {
        let e = per_list.entry(lists[j]).or_default();
        e.0 += 1;
        match a {
            Some(i) => {
                q.matched += 1;
                e.1 += 1;
                if prev[*i as usize][0] == cur[j][0] {
                    q.exact += 1;
                }
                inside = false;
            }
            None => {
                if !inside {
                    q.unmatched_runs += 1;
                }
                inside = true;
            }
        }
    }
    for (_, (n, k)) in per_list {
        q.worst_list_frac = q.worst_list_frac.min(k as f64 / n as f64);
    }
    q
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcs_len(a: &[u64], b: &[u64]) -> usize {
        let mut dp = vec![vec![0usize; b.len() + 1]; a.len() + 1];
        for i in 0..a.len() {
            for j in 0..b.len() {
                dp[i + 1][j + 1] = if a[i] == b[j] {
                    dp[i][j] + 1
                } else {
                    dp[i][j + 1].max(dp[i + 1][j])
                };
            }
        }
        dp[a.len()][b.len()]
    }

    #[test]
    fn t1_diff_is_a_longest_common_subsequence() {
        let mut r = 7u64;
        for _ in 0..300 {
            let mut next = || {
                r ^= r << 13;
                r ^= r >> 7;
                r ^= r << 17;
                r
            };
            let la = (next() % 30) as usize;
            let lb = (next() % 30) as usize;
            let a: Vec<u64> = (0..la).map(|_| next() % 4).collect();
            let b: Vec<u64> = (0..lb).map(|_| next() % 4).collect();
            let p = diff(&a, &b, 1000);
            assert!(p.windows(2).all(|w| w[0].0 < w[1].0 && w[0].1 < w[1].1));
            assert!(p.iter().all(|&(i, j)| a[i] == b[j]));
            assert_eq!(p.len(), lcs_len(&a, &b), "{a:?} {b:?}");
            let q = diff(&a, &b, 2);
            assert!(q.windows(2).all(|w| w[0].0 < w[1].0 && w[0].1 < w[1].1));
            assert!(q.iter().all(|&(i, j)| a[i] == b[j]));
        }
    }
}
