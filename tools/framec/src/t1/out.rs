// SPDX-License-Identifier: GPL-3.0-or-later
//! T1 tables: per frame and lag, levers, categories, programs, gap causes,
//! alignment; markdown summary and CSVs.

use super::{CAUSES, CUTOFF, CUTOFF_U, KEY, MODES, T1, first_cause};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::Path;

#[derive(Clone, Debug, Default)]
pub struct T1Frame {
    pub f: u64,
    /// (metric, ms) rows, printed as given.
    pub rows: Vec<(String, f64)>,
}

#[derive(Clone, Debug, Default)]
pub struct T1Report {
    pub frames: Vec<T1Frame>,
    pub notes: Vec<String>,
}

/// One table row: ordered (column, value).
#[derive(Clone, Debug, Default)]
pub struct Row(pub Vec<(String, String)>);

impl Row {
    fn s(mut self, k: &str, v: impl ToString) -> Row {
        self.0.push((k.into(), v.to_string()));
        self
    }
    fn f(self, k: &str, v: f64) -> Row {
        self.s(k, format!("{v:.6}"))
    }
    pub fn get(&self, k: &str) -> Option<&str> {
        self.0.iter().find(|x| x.0 == k).map(|x| x.1.as_str())
    }
    pub fn num(&self, k: &str) -> f64 {
        self.get(k).and_then(|v| v.parse().ok()).unwrap_or(0.0)
    }
}

pub fn write_csv(path: &Path, rows: &[Row]) -> Result<(), String> {
    let mut cols: Vec<String> = Vec::new();
    for r in rows {
        for (k, _) in &r.0 {
            if !cols.contains(k) {
                cols.push(k.clone());
            }
        }
    }
    let field = |s: &str| {
        if s.contains([',', '"', '\n']) {
            format!("\"{}\"", s.replace('"', "\"\""))
        } else {
            s.to_string()
        }
    };
    let mut s = cols.iter().map(|c| field(c)).collect::<Vec<_>>().join(",") + "\n";
    for r in rows {
        let line: Vec<String> = cols.iter().map(|c| field(r.get(c).unwrap_or(""))).collect();
        s += &(line.join(",") + "\n");
    }
    std::fs::write(path, s).map_err(|e| format!("{}: {e}", path.display()))
}

/// Per-frame sums at one lag.
#[derive(Clone, Debug, Default)]
pub struct FrameSums {
    pub fi: usize,
    pub gpu: f64,
    pub u: f64,
    pub unhashed: f64,
    pub p: [f64; 3],
    pub psub: [f64; 3],
    pub violations: usize,
    pub violations_exec: usize,
    pub gap: BTreeMap<&'static str, f64>,
    pub gap_any: BTreeMap<&'static str, f64>,
}

impl<'a> T1<'a> {
    pub fn nf(&self) -> usize {
        self.cap.work.len()
    }

    pub fn sums(&self, fi: usize, k: usize) -> FrameSums {
        let lag = &self.lags[&k];
        let mut s = FrameSums {
            fi,
            ..Default::default()
        };
        let cap = &self.cap;
        for &id in &cap.work[fi] {
            let ms = cap.ms(id);
            s.gpu += ms;
            match lag.u[id] {
                1 => s.u += ms,
                -1 => s.unhashed += ms,
                _ => {}
            }
            for m in 0..3 {
                if lag.ppass(m, id) {
                    s.p[m] += ms;
                } else if lag.p(m, id) {
                    s.psub[m] += ms;
                }
            }
            if lag.ppass(CUTOFF_U, id) && lag.u[id] == 0 {
                s.violations += 1;
            }
            if (lag.p(KEY, id) || lag.p(CUTOFF, id)) && lag.uexec[id] == 0 {
                s.violations_exec += 1;
            }
        }
        if let Some(mask) = &lag.mask {
            let mut seen = HashSet::new();
            for &id in &cap.work[fi] {
                let pid = cap.pass[id];
                if lag.u[id] == 1 && !lag.ppass(CUTOFF, id) {
                    for c in 0..CAUSES.len() {
                        if mask[CUTOFF][id] & (1 << c) != 0 {
                            *s.gap_any.entry(CAUSES[c]).or_default() += cap.ms(id);
                        }
                    }
                }
                if !seen.insert(pid) || lag.u[id] != 1 || lag.ppass(CUTOFF, id) {
                    continue;
                }
                let ids = &cap.passes[pid as usize];
                let mut own: BTreeMap<&str, f64> = BTreeMap::new();
                for &x in ids {
                    if let Some(c) = first_cause(mask[CUTOFF][x]) {
                        *own.entry(c).or_default() += cap.ms(x);
                    }
                }
                let dom = own
                    .iter()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|x| *x.0)
                    .unwrap_or("unaligned");
                for &x in ids {
                    let c = first_cause(mask[CUTOFF][x]).unwrap_or(dom);
                    *s.gap.entry(c).or_default() += cap.ms(x);
                }
            }
        }
        s
    }

    pub fn lag_sums(&self, k: usize) -> Vec<FrameSums> {
        if !self.lags.contains_key(&k) {
            return Vec::new();
        }
        (k..self.nf()).map(|fi| self.sums(fi, k)).collect()
    }

    /// Named memo sizes: lags 1, 1-2, 1-period, 1-max.
    pub fn lagsets(&self) -> Vec<(String, Vec<usize>)> {
        let have: Vec<usize> = self.lags.keys().copied().collect();
        let mut sets = vec![
            ("1-entry memo (lag 1)".to_string(), vec![1]),
            ("2-entry (lags 1-2)".to_string(), vec![1, 2]),
        ];
        if let Some(p) = self.opts.period.filter(|&p| p > 2) {
            sets.push((
                format!("{p}-entry (lags 1-{p}, jitter period)"),
                (1..=p).collect(),
            ));
        }
        if let Some(&mx) = have.last() {
            if mx > 2 && Some(mx) != self.opts.period {
                sets.push((format!("{mx}-entry (lags 1-{mx})"), (1..=mx).collect()));
            }
        }
        sets.into_iter()
            .filter(|(_, s)| s.iter().all(|k| self.lags.contains_key(k)))
            .collect()
    }

    /// Per node of frame fi: (U at any lag, P pass per mode at any lag, smallest P lag per mode).
    fn best(
        &self,
        fi: usize,
        set: &[usize],
    ) -> HashMap<usize, (bool, [bool; 3], [Option<usize>; 3])> {
        let ks: Vec<usize> = set.iter().copied().filter(|&k| fi >= k).collect();
        self.cap.work[fi]
            .iter()
            .map(|&id| {
                let u = ks.iter().any(|k| self.lags[k].u[id] == 1);
                let p = [0, 1, 2].map(|m| ks.iter().any(|k| self.lags[k].ppass(m, id)));
                let kmin =
                    [0, 1, 2].map(|m| ks.iter().copied().find(|k| self.lags[k].ppass(m, id)));
                (id, (u, p, kmin))
            })
            .collect()
    }

    pub fn lagset_row(&self, name: &str, set: &[usize]) -> Option<Row> {
        let mx = *set.iter().max()?;
        let frames: Vec<usize> = (mx..self.nf()).collect();
        if frames.is_empty() {
            return None;
        }
        let (mut gpu, mut u, mut p, mut restore, mut retained_max) =
            (0.0, 0.0, [0.0; 3], [0u64; 3], [0u64; 3]);
        for &fi in &frames {
            let b = self.best(fi, set);
            let mut spans: [HashMap<(u32, usize), HashSet<(u64, u64)>>; 3] = Default::default();
            for &id in &self.cap.work[fi] {
                let ms = self.cap.ms(id);
                gpu += ms;
                let (bu, bp, kmin) = b[&id];
                if bu {
                    u += ms;
                }
                for m in 0..3 {
                    if bp[m] {
                        p[m] += ms;
                    }
                    if let Some(k) = kmin[m].filter(|&k| k > 1) {
                        spans[m]
                            .entry((self.cap.pass[id], k))
                            .or_default()
                            .extend(self.cap.ir.nodes[id].w.iter().copied());
                    }
                }
            }
            for m in 0..3 {
                let mut ret = 0;
                for ((_, k), sp) in &spans[m] {
                    let bytes: u64 = sp.iter().map(|s| s.1 - s.0).sum();
                    ret += bytes * *k as u64;
                    restore[m] += bytes;
                }
                retained_max[m] = retained_max[m].max(ret);
            }
        }
        let n = frames.len() as f64;
        let mib = (1 << 20) as f64;
        let mut r = Row::default()
            .s("lever", name)
            .s("frames", frames.len())
            .f("gpu_ms", gpu / n)
            .f("U", u / n)
            .f("P_key", p[0] / n)
            .f("P_cutoff", p[1] / n)
            .f("P_cutoff_u", p[2] / n);
        for (m, suf) in [(CUTOFF, ""), (CUTOFF_U, "_u")] {
            let rb = restore[m] as f64 / n;
            r = r
                .f(
                    &format!("retained_MiB_max{suf}"),
                    retained_max[m] as f64 / mib,
                )
                .f(&format!("restore_MiB{suf}"), rb / mib)
                .f(
                    &format!("restore_ms_est{suf}"),
                    rb * 2.0 / (self.opts.bandwidth_gbs * 1e9) * 1e3,
                );
        }
        Some(r)
    }

    /// Lag-1 provable passes: true if skipping leaves memory right for every reader (all writers of
    /// its spans in the frame are skipped and no executed command reads them between the first and
    /// last of those writers), false if it needs a retained copy.
    pub fn in_place(&self, fi: usize) -> HashMap<u32, bool> {
        const G: u64 = 1 << 16;
        let lag = &self.lags[&1];
        let cap = &self.cap;
        let mut idx: HashMap<u64, Vec<(usize, bool, u64, u64)>> = HashMap::new();
        for (pos, &id) in cap.work[fi].iter().enumerate() {
            let nd = &cap.ir.nodes[id];
            for (w, spans) in [(true, &nd.w), (false, &nd.r)] {
                for &(s, e) in spans {
                    for g in s / G..=((e - 1) / G).min(s / G + 4096) {
                        idx.entry(g).or_default().push((pos, w, s, e));
                    }
                }
            }
        }
        let skip: HashSet<usize> = cap.work[fi]
            .iter()
            .enumerate()
            .filter(|(_, id)| lag.ppass(CUTOFF, **id))
            .map(|(p, _)| p)
            .collect();
        let mut by_pass: BTreeMap<u32, HashSet<(u64, u64)>> = BTreeMap::new();
        for &p in &skip {
            let id = cap.work[fi][p];
            by_pass
                .entry(cap.pass[id])
                .or_default()
                .extend(cap.ir.nodes[id].w.iter().copied());
        }
        let mut out = HashMap::new();
        for (pid, spans) in by_pass {
            let mut ok = true;
            'spans: for (s, e) in spans {
                let mut hits: HashSet<(usize, bool)> = HashSet::new();
                for g in s / G..=((e - 1) / G).min(s / G + 4096) {
                    for &(p, w, a, b) in idx.get(&g).map(|v| v.as_slice()).unwrap_or(&[]) {
                        if a < e && s < b {
                            hits.insert((p, w));
                        }
                    }
                }
                let writers: Vec<usize> = hits.iter().filter(|x| x.1).map(|x| x.0).collect();
                if writers.iter().any(|p| !skip.contains(p)) {
                    ok = false;
                    break 'spans;
                }
                let (lo, hi) = (
                    writers.iter().min().copied().unwrap_or(0),
                    writers.iter().max().copied().unwrap_or(0),
                );
                if hits
                    .iter()
                    .any(|&(p, w)| !w && !skip.contains(&p) && lo < p && p < hi)
                {
                    ok = false;
                    break 'spans;
                }
            }
            out.insert(pid, ok);
        }
        out
    }

    pub fn in_place_row(&self) -> Option<(f64, f64, f64)> {
        self.lags.get(&1)?;
        let (mut ip, mut nip, mut bytes) = (0.0, 0.0, 0u64);
        let frames: Vec<usize> = (1..self.nf()).collect();
        for &fi in &frames {
            let res = self.in_place(fi);
            let mut spans: HashMap<u32, HashSet<(u64, u64)>> = HashMap::new();
            for &id in &self.cap.work[fi] {
                match res.get(&self.cap.pass[id]) {
                    Some(true) => ip += self.cap.ms(id),
                    Some(false) => {
                        nip += self.cap.ms(id);
                        spans
                            .entry(self.cap.pass[id])
                            .or_default()
                            .extend(self.cap.ir.nodes[id].w.iter().copied());
                    }
                    None => {}
                }
            }
            bytes += spans
                .values()
                .flat_map(|s| s.iter())
                .map(|s| s.1 - s.0)
                .sum::<u64>();
        }
        let n = frames.len().max(1) as f64;
        Some((ip / n, nip / n, bytes as f64 / n))
    }

    /// U at tile granularity (lag 1): passes not U count the fraction of equal tiles ("oht").
    pub fn tile_row(&self) -> Option<(f64, f64, f64, usize)> {
        let lag = self.lags.get(&1)?;
        let cap = &self.cap;
        let tiles = |id: usize| -> Vec<(u64, Option<(u64, u64)>, u64, Vec<String>)> {
            cap.ir.nodes[id]
                .extra
                .get("oht")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|e| {
                            let e = e.as_array()?;
                            let sub = e.get(3).and_then(|s| s.as_array()).map(|s| {
                                (
                                    s[0].as_u64().unwrap_or(0),
                                    s.get(1).and_then(|x| x.as_u64()).unwrap_or(0),
                                )
                            });
                            Some((
                                e.first()?.as_u64()?,
                                sub,
                                e.get(1)?.as_u64()?,
                                e.get(2)?
                                    .as_array()?
                                    .iter()
                                    .map(|h| h.as_str().unwrap_or("").to_string())
                                    .collect(),
                            ))
                        })
                        .collect()
                })
                .unwrap_or_default()
        };
        let (mut red, mut tot, mut covered, mut any) = (0.0, 0.0, 0.0, false);
        let frames = self.nf().saturating_sub(1);
        for fi in 1..self.nf() {
            let mut seen = HashSet::new();
            for &id in &cap.work[fi] {
                tot += cap.ms(id);
                let pid = cap.pass[id];
                if !seen.insert(pid) {
                    continue;
                }
                let ids = &cap.passes[pid as usize];
                let ms: f64 = ids.iter().map(|&x| cap.ms(x)).sum();
                if lag.u[id] == 1 {
                    red += ms;
                    covered += ms;
                    continue;
                }
                let mut fr = Vec::new();
                for &x in ids {
                    let Some(y) = cap.partner(x, 1) else { continue };
                    let ty = tiles(y);
                    for (w, sub, size, hs) in tiles(x) {
                        if let Some(o) = ty.iter().find(|o| {
                            o.0 == w && o.1 == sub && o.2 == size && o.3.len() == hs.len()
                        }) {
                            if !hs.is_empty() {
                                fr.push(
                                    hs.iter().zip(&o.3).filter(|(a, b)| a == b).count() as f64
                                        / hs.len() as f64,
                                );
                            }
                        }
                    }
                }
                if !fr.is_empty() {
                    any = true;
                    covered += ms;
                    red += ms * fr.iter().sum::<f64>() / fr.len() as f64;
                }
            }
        }
        if !any || frames == 0 {
            return None;
        }
        let n = frames as f64;
        Some((red / n, tot / n, covered / n, frames))
    }

    pub fn by_category(&self, set: &[usize]) -> Vec<Row> {
        self.group(set, |id| self.cap.cat[id].to_string(), "category")
    }

    pub fn by_program(&self, set: &[usize], top: usize) -> Vec<Row> {
        let mut rows = self.group(
            set,
            |id| {
                let nd = &self.cap.ir.nodes[id];
                if nd.progs.is_empty() {
                    nd.kind.clone()
                } else {
                    nd.progs.join("|")
                }
            },
            "program",
        );
        rows.sort_by(|a, b| {
            b.num("U")
                .max(b.num("U_best"))
                .total_cmp(&a.num("U").max(a.num("U_best")))
                .then(b.num("gpu_ms").total_cmp(&a.num("gpu_ms")))
        });
        rows.truncate(top);
        rows
    }

    fn group(&self, set: &[usize], key: impl Fn(usize) -> String, name: &str) -> Vec<Row> {
        let Some(lag) = self.lags.get(&1) else {
            return Vec::new();
        };
        let mx = set.iter().copied().max().unwrap_or(1).max(1);
        let frames: Vec<usize> = (mx..self.nf()).collect();
        #[derive(Default)]
        struct Acc {
            cmds: f64,
            gpu: f64,
            u: f64,
            p: [f64; 3],
            psub: f64,
            ub: f64,
            pb: f64,
            cat: BTreeMap<&'static str, usize>,
            gap: BTreeMap<&'static str, f64>,
        }
        let mut acc: BTreeMap<String, Acc> = BTreeMap::new();
        for &fi in &frames {
            let b = self.best(fi, set);
            for &id in &self.cap.work[fi] {
                let ms = self.cap.ms(id);
                let a = acc.entry(key(id)).or_default();
                a.cmds += 1.0;
                a.gpu += ms;
                *a.cat.entry(self.cap.cat[id]).or_default() += 1;
                if lag.u[id] == 1 {
                    a.u += ms;
                    if !lag.ppass(CUTOFF, id) {
                        let c = lag
                            .mask
                            .as_ref()
                            .and_then(|m| first_cause(m[CUTOFF][id]))
                            .unwrap_or("pass_member");
                        *a.gap.entry(c).or_default() += ms;
                    }
                }
                for m in 0..3 {
                    if lag.ppass(m, id) {
                        a.p[m] += ms;
                    }
                }
                if lag.p(CUTOFF, id) && !lag.ppass(CUTOFF, id) {
                    a.psub += ms;
                }
                let (bu, bp, _) = b[&id];
                if bu {
                    a.ub += ms;
                }
                if bp[CUTOFF] {
                    a.pb += ms;
                }
            }
        }
        let n = frames.len().max(1) as f64;
        let mut rows: Vec<Row> = acc
            .into_iter()
            .map(|(k, a)| {
                let cat = a.cat.iter().max_by_key(|x| x.1).map(|x| *x.0).unwrap_or("");
                let mut r = Row::default().s(name, &k);
                if name != "category" {
                    r = r.s("category", cat);
                }
                let mut r = r
                    .f("cmds", a.cmds / n)
                    .f("gpu_ms", a.gpu / n)
                    .f("U", a.u / n)
                    .f("P_key", a.p[0] / n)
                    .f("P_cutoff", a.p[1] / n)
                    .f("P_cutoff_u", a.p[2] / n)
                    .f("Psub_cutoff", a.psub / n)
                    .f("U_best", a.ub / n)
                    .f("P_cutoff_best", a.pb / n);
                for (c, v) in a.gap {
                    r = r.f(&format!("gap_{c}"), v / n);
                }
                r
            })
            .collect();
        rows.sort_by(|a, b| b.num("gpu_ms").total_cmp(&a.num("gpu_ms")));
        rows
    }
}

fn mean(v: &[FrameSums], f: impl Fn(&FrameSums) -> f64) -> f64 {
    if v.is_empty() {
        0.0
    } else {
        v.iter().map(&f).sum::<f64>() / v.len() as f64
    }
}

/// Lever table rows (lag 1, memo sizes, tiles, jitter-off).
pub fn levers(t: &T1, off: Option<&T1>) -> Vec<Row> {
    let mut rows = Vec::new();
    let l1 = t.lag_sums(1);
    if l1.is_empty() {
        return rows;
    }
    let g = mean(&l1, |s| s.gpu);
    let add = |rows: &mut Vec<Row>,
               name: &str,
               ms: Option<f64>,
               gpu: f64,
               frames: usize,
               note: String| {
        let r = Row::default().s("lever", name);
        let r = match ms {
            Some(v) => r
                .f("ms", v)
                .f("share", if gpu > 0.0 { v / gpu } else { 0.0 }),
            None => r.s("ms", "").s("share", ""),
        };
        rows.push(r.s("frames", frames).f("gpu_ms", gpu).s("note", note));
    };
    let n = l1.len();
    add(
        &mut rows,
        "U: output-redundant passes (lag 1, upper bound)",
        Some(mean(&l1, |s| s.u)),
        g,
        n,
        "oracle: output hashes equal".into(),
    );
    add(
        &mut rows,
        "P strict: input keys only (lag 1)",
        Some(mean(&l1, |s| s.p[KEY])),
        g,
        n,
        "producers must themselves be provable; no output hashing at runtime".into(),
    );
    let ip = t.in_place_row().unwrap_or_default();
    add(
        &mut rows,
        "P + early cutoff (lag 1)",
        Some(mean(&l1, |s| s.p[CUTOFF])),
        g,
        n,
        format!(
            "a card-written byte is same if its producer's output hash is unchanged (runtime hashes outputs); in place {:.3} ms, needs a retained copy {:.3} ms ({:.1} MiB/frame)",
            ip.0,
            ip.1,
            ip.2 / (1 << 20) as f64
        ),
    );
    add(&mut rows, "P + cutoff + unknown accesses resolved (lag 1)", Some(mean(&l1, |s| s.p[CUTOFF_U])), g, n, "u=true cmds count as known when their outputs are equal (span resolution / lifted footprints)".into());
    add(
        &mut rows,
        "sub-pass: provable cmds inside non-provable passes (lag 1)",
        Some(mean(&l1, |s| s.psub[CUTOFF])),
        g,
        n,
        "needs an order-independent merge (static shadow draws); not in the rows above".into(),
    );
    for (name, set) in t.lagsets() {
        if set == [1] {
            continue;
        }
        if let Some(r) = t.lagset_row(&name, &set) {
            let note = format!(
                "U {:.3} ms; retained outputs up to {:.1} MiB; restore copies {:.1} MiB/frame (~{:.3} ms est.)",
                r.num("U"),
                r.num("retained_MiB_max"),
                r.num("restore_MiB"),
                r.num("restore_ms_est")
            );
            let fr = r.num("frames") as usize;
            add(
                &mut rows,
                &format!("P + cutoff, {name}"),
                Some(r.num("P_cutoff")),
                r.num("gpu_ms"),
                fr,
                note,
            );
            let note_u = format!(
                "U {:.3} ms; retained outputs up to {:.1} MiB; restore copies {:.1} MiB/frame (~{:.3} ms est.)",
                r.num("U"),
                r.num("retained_MiB_max_u"),
                r.num("restore_MiB_u"),
                r.num("restore_ms_est_u")
            );
            add(
                &mut rows,
                &format!("P + cutoff + unknown resolved, {name}"),
                Some(r.num("P_cutoff_u")),
                r.num("gpu_ms"),
                fr,
                note_u,
            );
        }
    }
    match t.tile_row() {
        Some((red, gpu, cov, fr)) => add(
            &mut rows,
            "U at 64 px tile granularity (lag 1, upper bound)",
            Some(red),
            gpu,
            fr,
            format!("tile hashes cover {cov:.3} ms of the frame"),
        ),
        None => add(
            &mut rows,
            "U at tile granularity",
            None,
            g,
            0,
            "not captured (no oht)".into(),
        ),
    }
    match off.map(|o| o.lag_sums(1)).filter(|v| !v.is_empty()) {
        Some(o1) => {
            let go = mean(&o1, |s| s.gpu);
            for (label, v) in [
                ("U", mean(&o1, |s| s.u)),
                ("P + cutoff", mean(&o1, |s| s.p[CUTOFF])),
                (
                    "P + cutoff + unknown resolved",
                    mean(&o1, |s| s.p[CUTOFF_U]),
                ),
            ] {
                add(
                    &mut rows,
                    &format!("jitter-off capture: {label} (lag 1)"),
                    Some(v),
                    go,
                    o1.len(),
                    "diagnostic capture, not a shipping change".into(),
                );
            }
        }
        None => add(
            &mut rows,
            "jitter-off capture",
            None,
            g,
            0,
            "no --jitter-off capture given".into(),
        ),
    }
    rows
}

fn frame_rows(t: &T1) -> Vec<Row> {
    let mut rows = Vec::new();
    for &k in t.lags.keys() {
        for s in t.lag_sums(k) {
            let mut r = Row::default()
                .s("frame", t.cap.ir.frames[s.fi].f)
                .s("lag", k)
                .s("cmds", t.cap.work[s.fi].len())
                .f("gpu_ms", s.gpu)
                .f("U", s.u)
                .f("U_unhashed", s.unhashed);
            for m in 0..3 {
                r = r
                    .f(&format!("P_{}", MODES[m]), s.p[m])
                    .f(&format!("Psub_{}", MODES[m]), s.psub[m]);
            }
            r = r
                .s("violations", s.violations)
                .s("violations_exec", s.violations_exec);
            for c in CAUSES {
                if let Some(v) = s.gap.get(c) {
                    r = r.f(&format!("gap_{c}"), *v);
                }
            }
            if let Some(q) = t.cap.quality.get(&(s.fi, k)) {
                r = r.f("aligned_frac", q.matched as f64 / q.nodes.max(1) as f64);
            }
            rows.push(r);
        }
    }
    rows
}

fn alignment_rows(t: &T1) -> Vec<Row> {
    t.cap
        .quality
        .iter()
        .map(|(&(fi, k), q)| {
            Row::default()
                .s("frame", t.cap.ir.frames[fi].f)
                .s("lag", k)
                .s("nodes", q.nodes)
                .s("prev_nodes", q.prev_nodes)
                .s("matched", q.matched)
                .s("exact", q.exact)
                .s("inserted", q.nodes - q.matched)
                .s("deleted", q.prev_nodes - q.matched)
                .s("unmatched_runs", q.unmatched_runs)
                .f("worst_list_matched_frac", q.worst_list_frac)
        })
        .collect()
}

fn pct(a: f64, b: f64) -> String {
    if b > 0.0 {
        format!("{:.1}%", 100.0 * a / b)
    } else {
        "n/a".into()
    }
}

pub fn summary(t: &T1, levers: &[Row], cats: &[Row], progs: &[Row]) -> String {
    let cap = &t.cap;
    let ir = cap.ir;
    let mut s = String::from("# T1 census: exact frame-to-frame redundancy\n\n");
    let nf = t.nf();
    let cmds: usize = cap.work.iter().map(|w| w.len()).sum();
    let hashed = cap
        .work
        .iter()
        .flatten()
        .filter(|&&id| !ir.nodes[id].oh.is_empty())
        .count();
    let _ = writeln!(
        s,
        "Capture: {nf} frames ({}..{}), {:.0} work cmds/frame, screen {:?}, lags {:?}, jitter period {}. Timing: {:.0}% of cmds timestamped (rest modelled); ms are exclusive shares of busy GPU time.",
        ir.frames.first().map(|f| f.f).unwrap_or(0),
        ir.frames.last().map(|f| f.f).unwrap_or(0),
        cmds as f64 / nf.max(1) as f64,
        cap.screen,
        t.lags.keys().collect::<Vec<_>>(),
        t.opts
            .period
            .map(|p| p.to_string())
            .unwrap_or("unknown".into()),
        cap.t.timed_fraction * 100.0
    );
    if hashed == 0 {
        s += "\n**No output hashes (oh) on the tape: U is unknown everywhere.**\n";
    }
    s += "\n## Levers (mean per frame, lag 1 unless stated)\n\n| lever | ms | share of GPU ms | note |\n|---|---:|---:|---|\n";
    for r in levers {
        let ms = r
            .get("ms")
            .filter(|v| !v.is_empty())
            .map(|_| format!("{:.3}", r.num("ms")))
            .unwrap_or("n/a".into());
        let sh = r
            .get("share")
            .filter(|v| !v.is_empty())
            .map(|_| format!("{:.1}%", 100.0 * r.num("share")))
            .unwrap_or("n/a".into());
        let _ = writeln!(
            s,
            "| {} | {ms} | {sh} | {} |",
            r.get("lever").unwrap_or(""),
            r.get("note").unwrap_or("")
        );
    }
    let l1 = t.lag_sums(1);
    if !l1.is_empty() {
        let g = mean(&l1, |x| x.gpu);
        let _ = writeln!(
            s,
            "\nFrame GPU ms: {g:.3}. Unhashed (U unknown): {:.3} ms. Soundness alarms: {} provable passes (cutoff+u) whose outputs changed, {} provable cmds (key/cutoff) whose own hash changed, over {} frames.",
            mean(&l1, |x| x.unhashed),
            l1.iter().map(|x| x.violations).sum::<usize>(),
            l1.iter().map(|x| x.violations_exec).sum::<usize>(),
            l1.len()
        );
        s += "\n## Gap U − P (cutoff, lag 1) by first cause\n\n| cause | ms | share of gap |\n|---|---:|---:|\n";
        let tot: f64 = CAUSES
            .iter()
            .map(|c| mean(&l1, |x| x.gap.get(c).copied().unwrap_or(0.0)))
            .sum();
        for c in CAUSES {
            let v = mean(&l1, |x| x.gap.get(c).copied().unwrap_or(0.0));
            if v > 0.0 {
                let _ = writeln!(s, "| {c} | {v:.3} | {} |", pct(v, tot));
            }
        }
        let any: Vec<String> = CAUSES
            .iter()
            .map(|c| (c, mean(&l1, |x| x.gap_any.get(c).copied().unwrap_or(0.0))))
            .filter(|x| x.1 > 0.0)
            .map(|(c, v)| format!("{c} {v:.3} ms"))
            .collect();
        let _ = writeln!(
            s,
            "\nAny cause (a cmd can have several): {}",
            any.join(", ")
        );
        let qs: Vec<&super::align::Quality> =
            (1..nf).filter_map(|fi| cap.quality.get(&(fi, 1))).collect();
        if !qs.is_empty() {
            let n = qs.len() as f64;
            let _ = writeln!(
                s,
                "\n## Alignment (lag 1)\n\nmatched {:.2}% of cmds (exact key {:.2}%), {:.1} inserted / {:.1} deleted cmds per frame in {:.1} runs; worst list {:.1}% matched.",
                100.0
                    * qs.iter()
                        .map(|q| q.matched as f64 / q.nodes.max(1) as f64)
                        .sum::<f64>()
                    / n,
                100.0
                    * qs.iter()
                        .map(|q| q.exact as f64 / q.nodes.max(1) as f64)
                        .sum::<f64>()
                    / n,
                qs.iter().map(|q| (q.nodes - q.matched) as f64).sum::<f64>() / n,
                qs.iter()
                    .map(|q| (q.prev_nodes - q.matched) as f64)
                    .sum::<f64>()
                    / n,
                qs.iter().map(|q| q.unmatched_runs as f64).sum::<f64>() / n,
                100.0 * qs.iter().map(|q| q.worst_list_frac).fold(1.0, f64::min)
            );
        }
    }
    s += "\n## By pass category (lag 1; *_best = best lag in the largest memo)\n\n| category | GPU ms | U | P key | P cutoff | P cutoff+u | sub-pass P | U best | P best |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n";
    for r in cats {
        let _ = writeln!(
            s,
            "| {} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} |",
            r.get("category").unwrap_or(""),
            r.num("gpu_ms"),
            r.num("U"),
            r.num("P_key"),
            r.num("P_cutoff"),
            r.num("P_cutoff_u"),
            r.num("Psub_cutoff"),
            r.num("U_best"),
            r.num("P_cutoff_best")
        );
    }
    s += "\n## Top programs by redundant ms (lag 1)\n\n| program | category | cmds | GPU ms | U | P cutoff | U best | P best | main gap |\n|---|---|---:|---:|---:|---:|---:|---:|---|\n";
    for r in progs {
        let gap =
            r.0.iter()
                .filter(|x| x.0.starts_with("gap_"))
                .max_by(|a, b| {
                    a.1.parse::<f64>()
                        .unwrap_or(0.0)
                        .total_cmp(&b.1.parse::<f64>().unwrap_or(0.0))
                })
                .map(|(k, v)| format!("{} {:.3}", &k[4..], v.parse::<f64>().unwrap_or(0.0)))
                .unwrap_or_default();
        let _ = writeln!(
            s,
            "| `{}` | {} | {:.0} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {gap} |",
            r.get("program").unwrap_or(""),
            r.get("category").unwrap_or(""),
            r.num("cmds"),
            r.num("gpu_ms"),
            r.num("U"),
            r.num("P_cutoff"),
            r.num("U_best"),
            r.num("P_cutoff_best")
        );
    }
    s += "\n## Per lag (mean over the frames that have that lag)\n\n| lag | frames | U | P key | P cutoff | P cutoff+u |\n|---:|---:|---:|---:|---:|---:|\n";
    for &k in t.lags.keys() {
        let v = t.lag_sums(k);
        let _ = writeln!(
            s,
            "| {k} | {} | {:.3} | {:.3} | {:.3} | {:.3} |",
            v.len(),
            mean(&v, |x| x.u),
            mean(&v, |x| x.p[0]),
            mean(&v, |x| x.p[1]),
            mean(&v, |x| x.p[2])
        );
    }
    s += "\nDefinitions: U = ms of passes whose every written span hashes equal to the aligned pass's in frame f−k. P = ms of passes whose every cmd is provably same (see `framec::t1`). Restore-copy ms are bandwidth estimates (2 × bytes / DRAM GB/s), not measured. Programs count as deterministic unless the tape says `det: false`.\n";
    s
}

/// Writes summary.md and the CSVs into `dir`; returns the summary.
pub fn write_all(t: &T1, off: Option<&T1>, dir: &Path, nodes: bool) -> Result<String, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let lv = levers(t, off);
    let biggest = t.lagsets().last().map(|x| x.1.clone()).unwrap_or(vec![1]);
    let cats = t.by_category(&biggest);
    let progs = t.by_program(&biggest, 30);
    write_csv(&dir.join("levers.csv"), &lv)?;
    write_csv(&dir.join("frames.csv"), &frame_rows(t))?;
    write_csv(&dir.join("categories.csv"), &cats)?;
    write_csv(&dir.join("programs.csv"), &progs)?;
    write_csv(&dir.join("alignment.csv"), &alignment_rows(t))?;
    let mut gap = Vec::new();
    for s in t.lag_sums(1) {
        for (c, v) in &s.gap {
            gap.push(
                Row::default()
                    .s("frame", t.cap.ir.frames[s.fi].f)
                    .s("cause", c)
                    .f("ms", *v),
            );
        }
    }
    write_csv(&dir.join("gap.csv"), &gap)?;
    if nodes {
        if let Some(lag) = t.lags.get(&1) {
            let mut rows = Vec::new();
            for fi in 1..t.nf() {
                for &id in &t.cap.work[fi] {
                    let nd = &t.cap.ir.nodes[id];
                    let mut r = Row::default()
                        .s("frame", t.cap.ir.frames[fi].f)
                        .s("id", id)
                        .s("list", nd.list)
                        .s("i", nd.i)
                        .s("kind", &nd.kind)
                        .s("program", nd.progs.join("|"))
                        .s("category", t.cap.cat[id])
                        .f("ms", t.cap.ms(id))
                        .s(
                            "aligned",
                            t.cap
                                .partner(id, 1)
                                .map(|x| x.to_string())
                                .unwrap_or_default(),
                        )
                        .s("U", lag.u[id])
                        .s("U_exec", lag.uexec[id]);
                    for m in 0..3 {
                        r = r
                            .s(&format!("P_{}", MODES[m]), lag.p(m, id) as u8)
                            .s(&format!("Ppass_{}", MODES[m]), lag.ppass(m, id) as u8);
                    }
                    let causes: Vec<&str> = (0..CAUSES.len())
                        .filter(|&c| {
                            lag.mask
                                .as_ref()
                                .map(|m| m[CUTOFF][id] & (1 << c) != 0)
                                .unwrap_or(false)
                        })
                        .map(|c| CAUSES[c])
                        .collect();
                    rows.push(r.s("causes", causes.join(" ")));
                }
            }
            write_csv(&dir.join("nodes.csv"), &rows)?;
        }
    }
    let md = summary(t, &lv, &cats, &progs);
    std::fs::write(dir.join("summary.md"), &md).map_err(|e| format!("{e}"))?;
    Ok(md)
}

/// Per-frame rows for the whole-frame report.
pub fn report(t: &T1) -> T1Report {
    let mut rep = T1Report::default();
    let Some(_) = t.lags.get(&1) else {
        rep.notes.push("T1: fewer than 2 frames".into());
        return rep;
    };
    let sets = t.lagsets();
    let big = sets.last().cloned();
    for s in t.lag_sums(1) {
        let mut rows = vec![
            ("gpu".to_string(), s.gpu),
            ("U".into(), s.u),
            ("P_key".into(), s.p[KEY]),
            ("P_cutoff".into(), s.p[CUTOFF]),
            ("P_cutoff_u".into(), s.p[CUTOFF_U]),
            ("Psub".into(), s.psub[CUTOFF]),
        ];
        if let Some((name, set)) = &big {
            if set.len() > 1 && s.fi >= *set.iter().max().unwrap() {
                let b = t.best(s.fi, set);
                let (mut u, mut p) = (0.0, 0.0);
                for &id in &t.cap.work[s.fi] {
                    let (bu, bp, _) = b[&id];
                    if bu {
                        u += t.cap.ms(id);
                    }
                    if bp[CUTOFF] {
                        p += t.cap.ms(id);
                    }
                }
                let n = name.split('-').next().unwrap_or("k");
                rows.push((format!("U_{n}memo"), u));
                rows.push((format!("P_cutoff_{n}memo"), p));
            }
        }
        rep.frames.push(T1Frame {
            f: t.cap.ir.frames[s.fi].f,
            rows,
        });
    }
    rep.notes.push("lag 1 vs the previous frame; ms = exclusive GPU share; P counts provable passes; `framec t1` writes the full tables".into());
    rep
}
