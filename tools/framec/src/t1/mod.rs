// SPDX-License-Identifier: GPL-3.0-or-later
//! T1 temporal memoization: how much of each frame's GPU time is exactly
//! redundant frame to frame.
//!
//! Every work command of frame f is aligned with a command of frame f-k
//! ([`align`]) and judged:
//! - **U** (upper bound): every span its pass writes hashes ("oh") equal to
//!   the aligned pass's. Draw passes hashed only at pass end count through
//!   their pass.
//! - **P** (provable): same kind/programs/shape, same root constants, a
//!   program not marked nondeterministic, and every byte it reads (plus the
//!   prior content of spans it only may write) proven equal: read hashes
//!   ("rh") equal, or the same last writer event and nothing in between, or
//!   the aligned writer of the aligned bytes and that writer is the same:
//!   mode `key`: the writer is itself provable; mode `cutoff` (early
//!   cutoff): or its output hash is unchanged; mode `cutoff_u`: like cutoff,
//!   and unknown-access commands count as known when their outputs are equal
//!   (the "reads resolved" lever). An unknown-access command (u) may write
//!   anything, so one between a byte's writer and its reader blocks the proof
//!   in `key`/`cutoff`; in `cutoff_u` only one whose declared writes overlap
//!   the bytes and whose outputs changed does.
//! - A pass is provable when all its commands are; the headline P counts
//!   provable passes, provable commands inside other passes are the sub-pass
//!   lever.
//! A lag-k hit means a memo keeping each pass's last k results would skip
//! the pass exactly; the best over lags 1..k is reported with the memory it
//! retains.

pub mod align;
pub mod out;

use crate::fnv::Fnv;
use crate::ir::{Class, Ev, Ir, Node, Piece};
use crate::spanmap::SpanSet;
use crate::timing::Timing;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};

pub use out::{T1Frame, T1Report};

pub const MODES: [&str; 3] = ["key", "cutoff", "cutoff_u"];
pub const KEY: usize = 0;
pub const CUTOFF: usize = 1;
pub const CUTOFF_U: usize = 2;

pub const CAUSES: [&str; 9] = [
    "unaligned",
    "structure",
    "nondeterministic",
    "root_constants",
    "cbv_bytes",
    "cpu_written",
    "cpu_moved",
    "card_input",
    "reads_unknown",
];
pub const UNALIGNED: u16 = 1 << 0;
pub const STRUCTURE: u16 = 1 << 1;
pub const NONDET: u16 = 1 << 2;
pub const ROOT_CONSTANTS: u16 = 1 << 3;
pub const CBV_BYTES: u16 = 1 << 4;
pub const CPU_WRITTEN: u16 = 1 << 5;
pub const CPU_MOVED: u16 = 1 << 6;
pub const CARD_INPUT: u16 = 1 << 7;
pub const READS_UNKNOWN: u16 = 1 << 8;

pub fn first_cause(mask: u16) -> Option<&'static str> {
    (0..CAUSES.len())
        .find(|&i| mask & (1 << i) != 0)
        .map(|i| CAUSES[i])
}

#[derive(Clone, Debug)]
pub struct T1Opts {
    /// Lags to compare against (frames back).
    pub lags: Vec<usize>,
    /// Jitter period (memo size row); default: meta `jitter_period`.
    pub period: Option<usize>,
    /// Render resolution for categories; default: meta `resolution`, else the most common largest target.
    pub screen: Option<(u64, u64)>,
    /// Edit budget of one Myers diff before the patience fallback.
    pub max_d: usize,
    /// DRAM bandwidth for restore-copy estimates (GB/s).
    pub bandwidth_gbs: f64,
}

impl Default for T1Opts {
    fn default() -> Self {
        T1Opts {
            lags: vec![1, 2],
            period: None,
            screen: None,
            max_d: 2000,
            bandwidth_gbs: 896.0,
        }
    }
}

impl T1Opts {
    /// Fills period/screen from a capture's meta.json where not set.
    pub fn with_meta(mut self, meta: Option<&Value>) -> Self {
        if let Some(m) = meta {
            if self.period.is_none() {
                self.period = m
                    .get("jitter_period")
                    .and_then(|v| v.as_u64())
                    .filter(|&p| p > 0)
                    .map(|p| p as usize);
            }
            if self.screen.is_none() {
                self.screen = match m.get("resolution") {
                    Some(Value::String(s)) => {
                        let mut it = s
                            .split(['x', 'X'])
                            .filter_map(|x| x.trim().parse::<u64>().ok());
                        it.next().zip(it.next())
                    }
                    Some(Value::Array(a)) if a.len() >= 2 => a[0].as_u64().zip(a[1].as_u64()),
                    _ => None,
                };
            }
        }
        self
    }
}

fn sz(s: (u64, u64)) -> u64 {
    s.1 - s.0
}

/// Output hash list of a pass: (span bytes, subresource, hash), in first-write order.
type PassOut = Option<Vec<(u64, Option<[u64; 2]>, u64)>>;

pub struct Cap<'a> {
    pub ir: &'a Ir,
    pub t: &'a Timing,
    /// Per frame, the work node ids in order.
    pub work: Vec<Vec<usize>>,
    /// Node id -> index in its frame's `work` (u32::MAX: not work).
    pub local: Vec<u32>,
    /// Node id -> pass id; pass id -> node ids.
    pub pass: Vec<u32>,
    pub passes: Vec<Vec<usize>>,
    pass_out: Vec<PassOut>,
    pub cat: Vec<&'static str>,
    pub keys: Vec<Vec<[u64; 3]>>,
    pub screen: Option<(u64, u64)>,
    pub aligns: HashMap<(usize, usize), Vec<Option<u32>>>,
    pub quality: BTreeMap<(usize, usize), align::Quality>,
    cut: Vec<Vec<usize>>,
    max_d: usize,
    /// Declared writes of unknown-access nodes by 64 KiB granule, in id order; spans too big to index.
    uidx: HashMap<u64, Vec<(usize, u64, u64)>>,
    ubig: Vec<(usize, u64, u64)>,
}

const UG: u64 = 1 << 16;

fn extra_ints(n: &Node, key: &str) -> Vec<usize> {
    n.extra
        .get(key)
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_u64().map(|x| x as usize))
                .collect()
        })
        .unwrap_or_default()
}

fn dims(v: &Value) -> Option<(u64, u64, u64)> {
    let a = v.as_array()?;
    let w = a.first()?.as_u64()?;
    let h = a.get(1)?.as_u64()?;
    let d = a.get(2).and_then(|x| x.as_u64()).unwrap_or(1);
    Some((w, h, d))
}

impl<'a> Cap<'a> {
    pub fn new(ir: &'a Ir, t: &'a Timing, opts: &T1Opts) -> Cap<'a> {
        let n = ir.nodes.len();
        let mut work = Vec::new();
        let mut local = vec![u32::MAX; n];
        let mut pass = vec![u32::MAX; n];
        let mut passes: Vec<Vec<usize>> = Vec::new();
        let mut keys = Vec::new();
        for fi in 0..ir.frames.len() {
            let ids: Vec<usize> = ir
                .frame_nodes(fi)
                .filter(|&id| ir.nodes[id].class().is_work())
                .collect();
            let mut last: Option<(u64, Vec<(u64, u64)>, Option<(u64, u64)>)> = None;
            for (j, &id) in ids.iter().enumerate() {
                local[id] = j as u32;
                let nd = &ir.nodes[id];
                let key = (nd.class() == Class::Draw).then(|| (nd.list, nd.rt.clone(), nd.ds));
                if key.is_none() || key != last || passes.is_empty() {
                    passes.push(Vec::new());
                }
                pass[id] = (passes.len() - 1) as u32;
                passes.last_mut().unwrap().push(id);
                last = key;
            }
            keys.push(ids.iter().map(|&id| align::keys(&ir.nodes[id])).collect());
            work.push(ids);
        }
        let cut: Vec<Vec<usize>> = ir.nodes.iter().map(|nd| extra_ints(nd, "oh_cut")).collect();
        let mut cap = Cap {
            ir,
            t,
            work,
            local,
            pass,
            passes,
            pass_out: Vec::new(),
            cat: vec![""; n],
            keys,
            screen: opts.screen,
            aligns: HashMap::new(),
            quality: BTreeMap::new(),
            cut,
            max_d: opts.max_d,
            uidx: HashMap::new(),
            ubig: Vec::new(),
        };
        for (id, nd) in ir.nodes.iter().enumerate().filter(|(_, nd)| nd.u) {
            for &(s, e) in &nd.w {
                if (e - 1) / UG - s / UG > 4096 {
                    cap.ubig.push((id, s, e));
                } else {
                    for g in s / UG..=(e - 1) / UG {
                        cap.uidx.entry(g).or_default().push((id, s, e));
                    }
                }
            }
        }
        if cap.screen.is_none() {
            cap.screen = cap.guess_screen();
        }
        cap.pass_out = (0..cap.passes.len())
            .map(|p| cap.compute_pass_out(p))
            .collect();
        for fi in 0..cap.work.len() {
            for &id in &cap.work[fi] {
                cap.cat[id] = cap.category(&ir.nodes[id]);
            }
        }
        cap
    }

    pub fn ms(&self, id: usize) -> f64 {
        self.t.share_ms.get(id).copied().unwrap_or(0.0)
    }

    pub fn frame_ms(&self, fi: usize) -> f64 {
        self.work[fi].iter().map(|&id| self.ms(id)).sum()
    }

    fn guess_screen(&self) -> Option<(u64, u64)> {
        let mut c: HashMap<(u64, u64), usize> = HashMap::new();
        for nd in &self.ir.nodes {
            if let Some(a) = nd.extra.get("rtd").and_then(|v| v.as_array()) {
                for d in a.iter().filter_map(dims) {
                    *c.entry((d.0, d.1)).or_default() += 1;
                }
            }
        }
        c.into_iter()
            .max_by_key(|&((w, h), n)| (w * h, n))
            .map(|x| x.0)
    }

    fn cls(&self, w: u64, h: u64, d: u64) -> &'static str {
        let (sw, sh) = self.screen.unwrap_or((0, 0));
        if d > 1 {
            return "lut";
        }
        if sw > 0 && w.abs_diff(sw) <= 16 && h.abs_diff(sh) <= 16 {
            return "full";
        }
        for s in 1..6 {
            if sw > 0 && w.abs_diff(sw >> s) <= 1 && h.abs_diff(sh >> s) <= 1 {
                return "sub";
            }
        }
        if w.max(h) <= 256 {
            return "lut";
        }
        if w == h { "square" } else { "other" }
    }

    fn cls_bytes(&self, s: (u64, u64)) -> &'static str {
        let b = sz(s);
        if b <= 256 * 256 * 8 {
            return "lut";
        }
        if let Some((w, h)) = self.screen {
            let px = w * h;
            for bpp in [1, 2, 4, 8, 16] {
                if b.abs_diff(px * bpp) * 10 <= px * bpp {
                    return "full";
                }
            }
        }
        "square"
    }

    /// Pass category from targets (dims from "rtd"/"dsd"/"wd" when present, else bytes).
    pub fn category(&self, n: &Node) -> &'static str {
        match n.class() {
            Class::Layer => return "larp layer",
            Class::Clear => return "clear",
            Class::Copy | Class::Resolve => return "copy/resolve",
            Class::RtBuild => return "rt build",
            Class::Draw | Class::Dispatch => {}
            _ => return "other",
        }
        if n.src == "layer" {
            return "larp layer";
        }
        if n.class() == Class::Draw {
            let rtd: Vec<(u64, u64, u64)> = n
                .extra
                .get("rtd")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(dims).collect())
                .unwrap_or_default();
            let dsd = n.extra.get("dsd").and_then(dims);
            let (rts, ds): (Vec<&str>, Option<&str>) = if !rtd.is_empty() || dsd.is_some() {
                (
                    rtd.iter().map(|&(w, h, d)| self.cls(w, h, d)).collect(),
                    dsd.map(|(w, h, _)| self.cls(w, h, 1)),
                )
            } else {
                (
                    n.rt.iter().map(|&s| self.cls_bytes(s)).collect(),
                    n.ds.map(|s| self.cls_bytes(s)),
                )
            };
            if rts.is_empty() {
                return match ds {
                    None => "draw (no targets)",
                    Some("full") => "depth prepass",
                    Some("lut") => "draw (depth only, small)",
                    Some(_) => "shadow",
                };
            }
            if rts.iter().all(|&c| c == "lut") {
                return "lut/sky";
            }
            return match rts[0] {
                "full" if rts.len() >= 2 => "g-buffer",
                "full" if n.ds.is_some() => "forward (full-res, depth)",
                "full" => "fullscreen (lighting/post)",
                "sub" => "post (downsampled)",
                _ => "draw (other targets)",
            };
        }
        let wd: Vec<(u64, u64, u64)> = n
            .extra
            .get("wd")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| {
                        x.as_array()
                            .and_then(|e| dims(&Value::Array(e[1..].to_vec())))
                    })
                    .collect()
            })
            .unwrap_or_default();
        if !wd.is_empty() {
            let c: Vec<&str> = wd.iter().map(|&(w, h, d)| self.cls(w, h, d)).collect();
            if c.iter().all(|&x| x == "lut") {
                return "compute: lut/sky";
            }
            if c.iter().any(|&x| x == "full" || x == "sub") {
                return "compute: screen";
            }
        }
        "compute: other"
    }

    fn compute_pass_out(&self, p: usize) -> PassOut {
        let mut order: Vec<(u64, u64)> = Vec::new();
        let mut fin: HashMap<((u64, u64), Option<[u64; 2]>), u64> = HashMap::new();
        for &id in &self.passes[p] {
            let nd = &self.ir.nodes[id];
            if !self.cut[id].is_empty() {
                return None;
            }
            for &s in &nd.w {
                if !order.contains(&s) {
                    order.push(s);
                }
            }
            for oh in &nd.oh {
                let h = crate::fnv::hash_str(&oh.h);
                if oh.w == usize::MAX {
                    for (wi, &s) in nd.w.iter().enumerate() {
                        let mut f = Fnv::new();
                        f.u64(h);
                        f.u64(wi as u64);
                        fin.insert((s, oh.sub), f.finish());
                    }
                } else if let Some(&s) = nd.w.get(oh.w) {
                    fin.insert((s, oh.sub), h);
                }
            }
        }
        if order.is_empty() {
            return None;
        }
        let mut out = Vec::new();
        for s in order {
            let mut subs: Vec<(Option<[u64; 2]>, u64)> = fin
                .iter()
                .filter(|(k, _)| k.0 == s)
                .map(|(k, &h)| (k.1, h))
                .collect();
            if subs.is_empty() {
                return None;
            }
            subs.sort();
            out.extend(subs.into_iter().map(|(sub, h)| (sz(s), sub, h)));
        }
        Some(out)
    }

    /// Hash of a node's outputs for write index `wi` (all its subresources), if hashed.
    fn write_hash(&self, id: usize, wi: usize) -> Option<u64> {
        if self.cut[id].contains(&wi) {
            return None;
        }
        let nd = &self.ir.nodes[id];
        let mut hs: Vec<(Option<[u64; 2]>, &str)> = nd
            .oh
            .iter()
            .filter(|o| o.w == wi || o.w == usize::MAX)
            .map(|o| (o.sub, o.h.as_str()))
            .collect();
        if hs.is_empty() {
            return None;
        }
        hs.sort();
        let mut f = Fnv::new();
        for (sub, h) in hs {
            f.u64(sub.map(|s| s[0] << 32 | s[1]).unwrap_or(u64::MAX));
            f.str(h);
        }
        Some(f.finish())
    }

    /// Whether all writes of a node are hashed and equal to another's (None: not both hashed).
    fn oh_equal(&self, a: usize, b: usize) -> Option<bool> {
        let (na, nb) = (&self.ir.nodes[a], &self.ir.nodes[b]);
        if na.w.len() != nb.w.len() || na.oh.is_empty() || nb.oh.is_empty() {
            return None;
        }
        for wi in 0..na.w.len() {
            match (self.write_hash(a, wi), self.write_hash(b, wi)) {
                (Some(x), Some(y)) if x != y => return Some(false),
                (Some(_), Some(_)) => {}
                _ => return None,
            }
        }
        Some(true)
    }

    /// Whether an unknown-access node with id in [lo, hi) passing `bad` declares a write overlapping [s, e).
    fn u_writes_overlap(
        &self,
        lo: usize,
        hi: usize,
        s: u64,
        e: u64,
        bad: impl Fn(usize) -> bool,
    ) -> bool {
        let hit =
            |&(id, a, b): &(usize, u64, u64)| id >= lo && id < hi && a < e && s < b && bad(id);
        if self.ubig.iter().any(hit) {
            return true;
        }
        let (g0, g1) = (s / UG, (e - 1) / UG);
        if g1 - g0 > 4096 {
            return self
                .uidx
                .iter()
                .any(|(g, v)| *g >= g0 && *g <= g1 && v.iter().any(hit));
        }
        (g0..=g1).any(|g| {
            self.uidx.get(&g).is_some_and(|v| {
                let start = v.partition_point(|x| x.0 < lo);
                v[start..].iter().take_while(|x| x.0 < hi).any(hit)
            })
        })
    }

    pub fn ensure_align(&mut self, fi: usize, k: usize) {
        if fi < k || self.aligns.contains_key(&(fi, k)) {
            return;
        }
        let m = align::align(&self.keys[fi - k], &self.keys[fi], self.max_d);
        let lists: Vec<u64> = self.work[fi]
            .iter()
            .map(|&id| self.ir.nodes[id].list)
            .collect();
        self.quality.insert(
            (fi, k),
            align::quality(&self.keys[fi - k], &self.keys[fi], &lists, &m),
        );
        self.aligns.insert((fi, k), m);
    }

    /// The node aligned with `id` in the frame `k` back.
    pub fn partner(&self, id: usize, k: usize) -> Option<usize> {
        let fi = self.ir.nodes[id].frame;
        if fi < k || self.local[id] == u32::MAX {
            return None;
        }
        let m = self.aligns.get(&(fi, k))?;
        m[self.local[id] as usize].map(|j| self.work[fi - k][j as usize])
    }
}

/// Results at one lag. Per node id: `u`/`uexec` 1 same, 0 changed, -1 unknown;
/// `bits` bit m = P in mode m, bit 3+m = its pass is P in mode m.
pub struct Lag {
    pub k: usize,
    pub u: Vec<i8>,
    pub uexec: Vec<i8>,
    pub bits: Vec<u8>,
    /// Cause masks per mode (kept for lag 1 only).
    pub mask: Option<[Vec<u16>; 3]>,
}

impl Lag {
    pub fn p(&self, mode: usize, id: usize) -> bool {
        self.bits[id] & (1 << mode) != 0
    }
    pub fn ppass(&self, mode: usize, id: usize) -> bool {
        self.bits[id] & (1 << (3 + mode)) != 0
    }
}

pub struct T1<'a> {
    pub cap: Cap<'a>,
    pub lags: BTreeMap<usize, Lag>,
    pub opts: T1Opts,
}

fn pieces(v: &[Piece], ri: usize) -> Vec<Piece> {
    let mut p: Vec<Piece> = v.iter().filter(|p| p.ri as usize == ri).copied().collect();
    p.sort_by_key(|p| p.s);
    p
}

fn clip(v: Vec<Piece>, keep: &[(u64, u64)]) -> Vec<Piece> {
    let mut out = Vec::new();
    for p in v {
        for &(s, e) in keep {
            let (a, b) = (p.s.max(s), p.e.min(e));
            if a < b {
                out.push(Piece { s: a, e: b, ..p });
            }
        }
    }
    out.sort_by_key(|p| p.s);
    out
}

impl<'a> T1<'a> {
    pub fn run(ir: &'a Ir, t: &'a Timing, opts: T1Opts) -> T1<'a> {
        let mut cap = Cap::new(ir, t, &opts);
        let nf = cap.work.len();
        let mut ks: Vec<usize> = opts
            .lags
            .iter()
            .copied()
            .filter(|&k| k > 0 && k < nf)
            .collect();
        ks.sort();
        ks.dedup();
        let mut lags = BTreeMap::new();
        for &k in &ks {
            for fi in k..nf {
                cap.ensure_align(fi, k);
            }
            let lag = Self::lag(&cap, k);
            lags.insert(k, lag);
        }
        T1 { cap, lags, opts }
    }

    fn lag(cap: &Cap, k: usize) -> Lag {
        let ir = cap.ir;
        let n = ir.nodes.len();
        let nf = cap.work.len();
        let mut lag = Lag {
            k,
            u: vec![-1; n],
            uexec: vec![-1; n],
            bits: vec![0; n],
            mask: (k == 1).then(|| [vec![0u16; n], vec![0u16; n], vec![0u16; n]]),
        };
        // U
        for fi in k..nf {
            let mut done: HashMap<u32, i8> = HashMap::new();
            for &id in &cap.work[fi] {
                let p2 = cap.partner(id, k);
                lag.uexec[id] = match p2 {
                    None => 0,
                    Some(b) => match cap.oh_equal(id, b) {
                        Some(true) => 1,
                        Some(false) => 0,
                        None => -1,
                    },
                };
                let pid = cap.pass[id];
                let v = *done.entry(pid).or_insert_with(|| {
                    let mut tgt: HashMap<u32, usize> = HashMap::new();
                    for &x in &cap.passes[pid as usize] {
                        if let Some(y) = cap.partner(x, k) {
                            *tgt.entry(cap.pass[y]).or_default() += 1;
                        }
                    }
                    match tgt
                        .into_iter()
                        .max_by_key(|&(p, c)| (c, std::cmp::Reverse(p)))
                    {
                        None => 0,
                        Some((pp, _)) => {
                            match (&cap.pass_out[pid as usize], &cap.pass_out[pp as usize]) {
                                (Some(a), Some(b)) => (a == b) as i8,
                                _ => -1,
                            }
                        }
                    }
                });
                lag.u[id] = v;
            }
        }
        // prefix count of unknown-access nodes that are not output-equal (blocking in cutoff_u)
        let mut unk = vec![0u32; n + 1];
        let mut bad = vec![0u32; n + 1];
        for id in 0..n {
            let u = ir.nodes[id].u;
            unk[id + 1] = unk[id] + u as u32;
            bad[id + 1] = bad[id] + (u && lag.u[id] != 1) as u32;
        }
        // u strictly between a (None: start) and b blocks in this mode
        // (key, cutoff: any; cutoff_u: one whose declared writes overlap the bytes and whose outputs changed)
        let between = |a: Option<usize>, b: usize, mode: usize, s: u64, e: u64| -> bool {
            let lo = a.map(|x| x + 1).unwrap_or(0);
            if lo >= b {
                return false;
            }
            if mode != CUTOFF_U {
                return unk[b] - unk[lo] > 0;
            }
            if bad[b] - bad[lo] == 0 {
                return false;
            }
            cap.u_writes_overlap(lo, b, s, e, |x| lag.u[x] != 1)
        };
        for fi in k..nf {
            for &id in &cap.work[fi] {
                let p2 = cap.partner(id, k);
                for mode in 0..3 {
                    let m = Self::check(cap, &lag, id, p2, k, mode, &between);
                    if m == 0 {
                        lag.bits[id] |= 1 << mode;
                    }
                    if let Some(mask) = lag.mask.as_mut() {
                        mask[mode][id] = m;
                    }
                }
            }
            for p in cap.work[fi]
                .iter()
                .map(|&id| cap.pass[id])
                .collect::<std::collections::BTreeSet<_>>()
            {
                let ids = &cap.passes[p as usize];
                for mode in 0..3 {
                    if ids.iter().all(|&x| lag.p(mode, x)) {
                        for &x in ids {
                            lag.bits[x] |= 1 << (3 + mode);
                        }
                    }
                }
            }
        }
        lag
    }

    fn check(
        cap: &Cap,
        lag: &Lag,
        id: usize,
        p2: Option<usize>,
        k: usize,
        mode: usize,
        between: &dyn Fn(Option<usize>, usize, usize, u64, u64) -> bool,
    ) -> u16 {
        let Some(id2) = p2 else { return UNALIGNED };
        let (a, b) = (&cap.ir.nodes[id], &cap.ir.nodes[id2]);
        if a.kind != b.kind
            || a.progs != b.progs
            || a.shape != b.shape
            || a.r.len() != b.r.len()
            || a.w.len() != b.w.len()
            || a.r.iter().zip(&b.r).any(|(x, y)| sz(*x) != sz(*y))
            || a.w.iter().zip(&b.w).any(|(x, y)| sz(*x) != sz(*y))
        {
            return STRUCTURE;
        }
        let mut m = 0u16;
        if a.det == Some(false) || b.det == Some(false) {
            m |= NONDET;
        }
        if a.rc != b.rc {
            m |= ROOT_CONSTANTS;
        }
        if a.u || b.u {
            if !(mode == CUTOFF_U && lag.u[id] == 1) {
                m |= READS_UNKNOWN;
            }
        }
        let rh = |n: &Node, j: usize| n.rh.iter().find(|x| x.0 == j).map(|x| x.1.clone());
        for j in 0..a.r.len() {
            if let (Some(x), Some(y)) = (rh(a, j), rh(b, j)) {
                if x != y {
                    m |= CBV_BYTES;
                }
                continue;
            }
            m |= Self::bytes(
                cap,
                lag,
                id,
                id2,
                a.r[j].0,
                b.r[j].0,
                pieces(&a.rd, j),
                pieces(&b.rd, j),
                k,
                mode,
                between,
            );
        }
        // spans only maybe written keep their prior content: it is an input too
        let (ma, mb) = (SpanSet::from_spans(&a.mw), SpanSet::from_spans(&b.mw));
        for wi in 0..a.w.len() {
            let (ka, kb) = (
                ma.missing(a.w[wi].0, a.w[wi].1),
                mb.missing(b.w[wi].0, b.w[wi].1),
            );
            if ka.is_empty() && kb.is_empty() {
                continue;
            }
            let (pa, pb) = (
                clip(pieces(&a.wprior, wi), &ka),
                clip(pieces(&b.wprior, wi), &kb),
            );
            m |= Self::bytes(
                cap, lag, id, id2, a.w[wi].0, b.w[wi].0, pa, pb, k, mode, between,
            );
        }
        m
    }

    /// Cause bits for one span's bytes (as pieces with their last writer), read by `id` at `base` and by `id2` at `base2`.
    #[allow(clippy::too_many_arguments)]
    fn bytes(
        cap: &Cap,
        lag: &Lag,
        id: usize,
        id2: usize,
        base: u64,
        base2: u64,
        pa: Vec<Piece>,
        pb: Vec<Piece>,
        k: usize,
        mode: usize,
        between: &dyn Fn(Option<usize>, usize, usize, u64, u64) -> bool,
    ) -> u16 {
        if pa.len() != pb.len() {
            return CARD_INPUT;
        }
        let host = |ev: Ev| match ev {
            Ev::Pre => true,
            Ev::Node(x) => cap.ir.nodes[x].class() == Class::Host,
        };
        let mut m = 0;
        for (x, y) in pa.iter().zip(&pb) {
            if x.s - base != y.s - base2 || x.e - base != y.e - base2 {
                return m | CARD_INPUT;
            }
            if x.ev == y.ev {
                if x.s != y.s {
                    m |= if host(x.ev) { CPU_MOVED } else { CARD_INPUT };
                } else if between(Some(id2), id, mode, x.s, x.e) {
                    m |= READS_UNKNOWN;
                }
                continue;
            }
            match (x.ev, y.ev) {
                (Ev::Node(wx), Ev::Node(wy)) if !host(x.ev) && !host(y.ev) => {
                    if cap.partner(wx, k) != Some(wy) {
                        m |= CARD_INPUT;
                        continue;
                    }
                    let same = lag.p(mode, wx)
                        || (mode != KEY
                            && {
                                let (nx, ny) = (&cap.ir.nodes[wx], &cap.ir.nodes[wy]);
                                let wi = nx.w.iter().position(|s| s.0 <= x.s && x.e <= s.1);
                                let wj = ny.w.iter().position(|s| s.0 <= y.s && y.e <= s.1);
                                match (wi, wj) {
                                    (Some(i), Some(j)) if i == j => {
                                        matches!((cap.write_hash(wx, i), cap.write_hash(wy, j)), (Some(h1), Some(h2)) if h1 == h2)
                                    }
                                    _ => false,
                                }
                            });
                    if !same {
                        m |= CARD_INPUT;
                    } else if between(Some(wx), id, mode, x.s, x.e)
                        || between(Some(wy), id2, mode, y.s, y.e)
                    {
                        m |= READS_UNKNOWN;
                    }
                }
                (ex, ey) if host(ex) || host(ey) => m |= CPU_WRITTEN,
                _ => m |= CARD_INPUT,
            }
        }
        m
    }
}

/// Jitter phase count from the tape's jitter lines ("n"), else the smallest repeat of (x, y).
pub fn jitter_period(tape: &crate::tape::Tape) -> Option<usize> {
    let lines: Vec<&serde_json::Value> =
        tape.frames.iter().filter_map(|f| f.jitter.last()).collect();
    if let Some(n) = lines
        .iter()
        .filter_map(|j| j.get("n").and_then(|v| v.as_u64()))
        .find(|&n| n > 1)
    {
        return Some(n as usize);
    }
    let xy: Vec<(String, String)> = lines
        .iter()
        .map(|j| {
            (
                j.get("x").map(|v| v.to_string()).unwrap_or_default(),
                j.get("y").map(|v| v.to_string()).unwrap_or_default(),
            )
        })
        .collect();
    (1..xy.len()).find(|&p| (p..xy.len()).all(|i| xy[i] == xy[i - p]) && xy.len() > p)
}

/// Entry point the whole-frame report calls.
pub fn analyze(ir: &Ir, t: &Timing, opts: &T1Opts) -> T1Report {
    let t1 = T1::run(ir, t, opts.clone());
    out::report(&t1)
}
