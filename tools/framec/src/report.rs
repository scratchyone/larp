// SPDX-License-Identifier: GPL-3.0-or-later
//! The one-command report: every analysis over a tape directory, printed,
//! plus CSVs and a summary for the evidence.

use crate::dead;
use crate::ir::{Class, Dep, Ir};
use crate::locality;
use crate::sched;
use crate::structure;
use crate::t1;
use crate::tape;
use crate::timing::{self, CostModel};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Default)]
pub struct Options {
    pub out: Option<PathBuf>,
    pub costs: Option<PathBuf>,
    pub cost_from: Option<PathBuf>,
    pub launch_us: f64,
    pub sched: sched::Params,
    pub loc: locality::Params,
    pub top: usize,
}

pub struct Analysis {
    pub ir: Ir,
    pub timing: timing::Timing,
    pub dead: dead::Dead,
    pub sched: Vec<sched::FrameSched>,
    pub loc: Vec<locality::FrameLocality>,
    pub structure: structure::Structure,
    pub t1: t1::T1Report,
}

pub fn analyze(ir: Ir, o: &Options) -> Result<Analysis, String> {
    let model = if let Some(p) = &o.costs {
        let mut m = CostModel::load_csv(p)?;
        m.launch_us = o.launch_us;
        Some(m)
    } else if let Some(d) = &o.cost_from {
        let other = Ir::build(&tape::load_dir(d)?);
        let mut m = CostModel::from_ir(&other);
        m.launch_us = o.launch_us;
        Some(m)
    } else if o.launch_us != 0.0 {
        let mut m = CostModel::from_ir(&ir);
        m.launch_us = o.launch_us;
        Some(m)
    } else {
        None
    };
    let timing = timing::time(&ir, model.as_ref());
    let dead = dead::analyze(&ir);
    let sched = sched::analyze(&ir, &timing, &o.sched);
    let loc = locality::analyze(&ir, &timing, &o.loc);
    let structure = structure::analyze(&ir, &timing);
    let t1 = t1::analyze(&ir, &timing, &t1::T1Opts::default());
    Ok(Analysis {
        ir,
        timing,
        dead,
        sched,
        loc,
        structure,
        t1,
    })
}

fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn mb(b: u64) -> f64 {
    b as f64 / (1 << 20) as f64
}

/// Writes CSVs into `out`, returns the text report.
pub fn render(a: &Analysis, o: &Options, out: Option<&Path>) -> Result<String, String> {
    let ir = &a.ir;
    let t = &a.timing;
    let mut s = String::new();
    let nf = ir.frames.len();
    let work: usize = ir.nodes.iter().filter(|n| n.class().is_work()).count();
    let mut by_dep: BTreeMap<&str, usize> = BTreeMap::new();
    for e in &ir.edges {
        *by_dep.entry(e.dep.name()).or_default() += 1;
    }
    let cross = ir.edges.iter().filter(|e| e.cross_frame).count();
    let unknown = ir.nodes.iter().filter(|n| n.u).count();
    let _ = writeln!(
        s,
        "framec: {} frames ({}..{}), {} GPU commands, {} unknown-access, {} edges {:?}, {} cross-frame, {} unfenced cross-queue data dependences (+{} through unknown accesses)",
        nf,
        ir.frames.first().map_or(0, |f| f.f),
        ir.frames.last().map_or(0, |f| f.f),
        work,
        unknown,
        ir.edges.len(),
        by_dep,
        cross,
        ir.races.len(),
        ir.unknown_races
    );
    let mut unk_by: BTreeMap<String, usize> = BTreeMap::new();
    for n in ir.nodes.iter().filter(|n| n.u) {
        let k = if n.kind == "untaped" {
            "untaped list".to_string()
        } else {
            n.src.clone()
        };
        *unk_by.entry(k).or_default() += 1;
    }
    if !unk_by.is_empty() {
        let _ = writeln!(
            s,
            "unknown-access commands by source: {unk_by:?} (each orders against everything and keeps all memory live)"
        );
    }
    let _ = writeln!(
        s,
        "timing: {:.0}% of commands timestamped{}",
        t.timed_fraction * 100.0,
        if t.timed_fraction < 1.0 {
            " (rest from the cost model: medians per kind|programs, class defaults, + launch)"
        } else {
            ""
        }
    );
    let _ = writeln!(
        s,
        "\nper frame GPU ms: busy (union) / first-to-last / sum of durations"
    );
    for fi in 0..nf {
        let _ = writeln!(
            s,
            "  f{:<8} {:8.3} {:8.3} {:8.3}",
            ir.frames[fi].f, t.frame_busy_ms[fi], t.frame_span_ms[fi], t.frame_sum_ms[fi]
        );
    }

    // T1
    let _ = writeln!(s, "\nT1 temporal memoization");
    for n in &a.t1.notes {
        let _ = writeln!(s, "  {n}");
    }
    for fr in &a.t1.frames {
        let row: Vec<String> = fr.rows.iter().map(|(k, v)| format!("{k} {v:.3}")).collect();
        let _ = writeln!(s, "  f{:<8} {}", fr.f, row.join("  "));
    }

    // T2
    let _ = writeln!(
        s,
        "\nT2 dead work (live after the capture: everything, so the last frame is a lower bound)"
    );
    let _ = writeln!(
        s,
        "  frame     dead  dead_ms  first_order  iter_extra  dead_write_MB_of_live_nodes"
    );
    let mut t2rows = String::from(
        "frame,dead_nodes,dead_ms,first_order_nodes,iterated_extra_nodes,dead_write_bytes_live_nodes\n",
    );
    let mut by_prog: BTreeMap<String, (usize, f64)> = BTreeMap::new();
    for fi in 0..nf {
        let (mut dn, mut dms, mut fo, mut extra, mut dbl) = (0, 0.0, 0, 0, 0u64);
        for id in ir.frame_nodes(fi) {
            let n = &ir.nodes[id];
            if !n.class().is_work() {
                continue;
            }
            if a.dead.dead[id] {
                dn += 1;
                dms += t.share_ms[id];
                if !a.dead.first_order[id] {
                    extra += 1;
                }
                let e = by_prog
                    .entry(format!("{} {}", n.kind, n.progs.join("+")))
                    .or_default();
                e.0 += 1;
                e.1 += t.share_ms[id];
            } else {
                dbl += a.dead.dead_bytes[id];
            }
            if a.dead.first_order[id] {
                fo += 1;
            }
        }
        let _ = writeln!(
            s,
            "  f{:<8} {:5} {:8.3} {:12} {:11} {:10.1}",
            ir.frames[fi].f,
            dn,
            dms,
            fo,
            extra,
            mb(dbl)
        );
        let _ = writeln!(
            t2rows,
            "{},{dn},{dms:.6},{fo},{extra},{dbl}",
            ir.frames[fi].f
        );
    }
    let mut top: Vec<_> = by_prog.into_iter().collect();
    top.sort_by(|a, b| b.1.1.partial_cmp(&a.1.1).unwrap());
    if !top.is_empty() {
        let _ = writeln!(s, "  top dead (all frames): ");
        for (k, (n, ms)) in top.iter().take(o.top.max(5)) {
            let _ = writeln!(s, "    {ms:8.3} ms  {n:5}x  {k}");
        }
    }
    let nw = ir
        .nodes
        .iter()
        .filter(|n| n.class().is_work() && n.w.is_empty())
        .count();
    if nw > 0 {
        let _ = writeln!(s, "  {nw} commands declare no writes (not judged)");
    }

    // T3
    let _ = writeln!(
        s,
        "\nT3 scheduling on exact dependences (models, not measurements; CPU submission not modelled)"
    );
    let _ = writeln!(
        s,
        "  frame     work  title_bar  levels  1-disp_lvls/disp_lvls  width_hist[1,2-3,4-7,8-15,16-63,64+]  crit_ms  sum_ms (direct/compute/copy)  drain_meas_us"
    );
    let mut t3f = String::from(
        "frame,work_nodes,title_barriers,levels,single_dispatch_levels,dispatch_levels,w1,w2_3,w4_7,w8_15,w16_63,w64p,crit_ms,sum_ms,direct_ms,compute_ms,copy_ms,measured_drain_us\n",
    );
    let mut t3m = String::from("frame,model,drain_or_launch_us,width,overhead_us,ms\n");
    let mut model_avg: BTreeMap<(String, String, usize, String), (f64, usize)> = BTreeMap::new();
    for fs in &a.sched {
        let _ = writeln!(
            s,
            "  f{:<8} {:5} {:9} {:7} {:>10}/{:<10} {:?} {:8.3} {:8.3} ({:.3}/{:.3}/{:.3}) {}",
            fs.f,
            fs.work_nodes,
            fs.title_barriers,
            fs.levels,
            fs.single_dispatch_levels,
            fs.dispatch_levels,
            fs.width_hist,
            fs.crit_ms,
            fs.sum_ms,
            fs.sum_direct_ms,
            fs.sum_compute_ms,
            fs.sum_copy_ms,
            fs.measured_drain_us
                .map_or("-".into(), |d| format!("{d:.2}"))
        );
        let h = fs.width_hist;
        let _ = writeln!(
            t3f,
            "{},{},{},{},{},{},{},{},{},{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{}",
            fs.f,
            fs.work_nodes,
            fs.title_barriers,
            fs.levels,
            fs.single_dispatch_levels,
            fs.dispatch_levels,
            h[0],
            h[1],
            h[2],
            h[3],
            h[4],
            h[5],
            fs.crit_ms,
            fs.sum_ms,
            fs.sum_direct_ms,
            fs.sum_compute_ms,
            fs.sum_copy_ms,
            fs.measured_drain_us
                .map_or(String::new(), |d| format!("{d:.3}"))
        );
        for m in &fs.models {
            let _ = writeln!(
                t3m,
                "{},{},{},{},{},{:.6}",
                fs.f, m.model, m.drain_us, m.width, m.overhead_us, m.ms
            );
            let e = model_avg
                .entry((
                    m.model.clone(),
                    format!("{:.2}", m.drain_us),
                    m.width,
                    format!("{:.2}", m.overhead_us),
                ))
                .or_default();
            e.0 += m.ms;
            e.1 += 1;
        }
    }
    let crit_avg = a.sched.iter().map(|f| f.crit_ms).sum::<f64>() / a.sched.len().max(1) as f64;
    let _ = writeln!(
        s,
        "  mean over frames (ms); lower bound (unlimited width, free drains) = critical path {crit_avg:.3}"
    );
    let _ = writeln!(
        s,
        "    model   drain/launch_us  width  overhead_us      ms   vs title@same drain"
    );
    let title: BTreeMap<String, f64> = model_avg
        .iter()
        .filter(|(k, _)| k.0 == "title")
        .map(|(k, v)| (k.1.clone(), v.0 / v.1 as f64))
        .collect();
    for ((m, d, w, ov), (sum, n)) in &model_avg {
        let ms = sum / *n as f64;
        let vs = if m == "graph" {
            String::new()
        } else {
            title
                .get(d)
                .map_or(String::new(), |b| format!("{:+.3}", ms - b))
        };
        let _ = writeln!(s, "    {m:7} {d:>15} {w:6} {ov:>12} {ms:9.3}   {vs}");
    }

    // T4
    let _ = writeln!(
        s,
        "\nT4 producer->consumer locality (L2 {} MB, DRAM {} GB/s; reuse distance = bytes touched in between, summed)",
        o.loc.l2_bytes >> 20,
        o.loc.dram_gbs
    );
    let _ = writeln!(
        s,
        "  frame     RAW_MB   L2_hit_now_MB  new_hits_MB  est_saved_ms  same_grid_chains (MB)"
    );
    let mut t4c = String::from("frame,class,edges,bytes,hit_now_bytes,new_hit_bytes\n");
    let mut t4e =
        String::from("frame,from,to,class,bytes,reuse_distance,hit_now,hoistable,new_hit\n");
    let mut cls_tot: BTreeMap<String, locality::ClassStats> = BTreeMap::new();
    for fl in &a.loc {
        let _ = writeln!(
            s,
            "  f{:<8} {:8.1} {:14.1} {:12.1} {:13.4} {:6} ({:.1})",
            fl.f,
            mb(fl.raw_bytes),
            mb(fl.hit_now_bytes),
            mb(fl.new_hit_bytes),
            fl.est_saved_ms,
            fl.fusable_chains,
            mb(fl.fusable_bytes)
        );
        for (k, c) in &fl.by_class {
            let _ = writeln!(
                t4c,
                "{},{},{},{},{},{}",
                fl.f,
                csv_field(k),
                c.edges,
                c.bytes,
                c.hit_now_bytes,
                c.new_hit_bytes
            );
            let e = cls_tot.entry(k.clone()).or_default();
            e.edges += c.edges;
            e.bytes += c.bytes;
            e.hit_now_bytes += c.hit_now_bytes;
            e.new_hit_bytes += c.new_hit_bytes;
        }
        let mut es: Vec<&locality::PairEdge> = fl.edges.iter().collect();
        es.sort_by_key(|e| std::cmp::Reverse(e.bytes));
        for e in es.iter().take(2000) {
            let _ = writeln!(
                t4e,
                "{},{},{},{},{},{},{},{},{}",
                fl.f,
                e.from,
                e.to,
                csv_field(&e.class),
                e.bytes,
                e.dist,
                e.hit_now,
                e.hoistable,
                e.new_hit
            );
        }
    }
    let ip: (usize, u64) = a.loc.iter().fold((0, 0), |a, f| {
        (a.0 + f.in_pass_edges, a.1 + f.in_pass_bytes)
    });
    let _ = writeln!(
        s,
        "  (left out: {} in-pass raster edges, {:.1} MB)",
        ip.0,
        mb(ip.1)
    );
    let _ = writeln!(
        s,
        "  by pair class (all frames): edges, MB, hit-now MB, new-hit MB"
    );
    for (k, c) in &cls_tot {
        let _ = writeln!(
            s,
            "    {k:34} {:7} {:10.1} {:10.1} {:10.1}",
            c.edges,
            mb(c.bytes),
            mb(c.hit_now_bytes),
            mb(c.new_hit_bytes)
        );
    }

    // Structure
    let st = &a.structure;
    let _ = writeln!(
        s,
        "\nframe structure: distinct hashes exact/structure/programs = {:?} over {} frames; guard misses of {}: last frame only {:?}, last {} frames {:?}",
        st.distinct,
        nf,
        nf.saturating_sub(1),
        st.misses,
        structure::KEEP,
        st.misses_keep
    );
    let mut stc = String::from(
        "frame,exact,structure,programs,lists,lists_recurring,list_ms,list_ms_recurring,top_changes\n",
    );
    for fs in &st.frames {
        let ch: Vec<String> = fs
            .top_changes
            .iter()
            .map(|(k, d)| format!("{d:+} {k}"))
            .collect();
        let _ = writeln!(
            s,
            "  f{:<8} {:016x} {:016x} {:016x}  lists recurring {}/{} ({:.3}/{:.3} ms)  {}",
            fs.f,
            fs.exact,
            fs.structure,
            fs.programs,
            fs.lists_recurring,
            fs.lists,
            fs.list_ms_recurring,
            fs.list_ms,
            ch.join("; ")
        );
        let _ = writeln!(
            stc,
            "{},{:016x},{:016x},{:016x},{},{},{:.6},{:.6},{}",
            fs.f,
            fs.exact,
            fs.structure,
            fs.programs,
            fs.lists,
            fs.lists_recurring,
            fs.list_ms,
            fs.list_ms_recurring,
            csv_field(&ch.join("; "))
        );
    }

    // Headline: ms each analysis would remove, mean per frame.
    let mut h = String::new();
    let mean = |v: &[f64]| {
        if v.is_empty() {
            0.0
        } else {
            v.iter().sum::<f64>() / v.len() as f64
        }
    };
    let busy = mean(&t.frame_busy_ms);
    let _ = writeln!(
        h,
        "HEADLINE (mean per frame over {nf} frames; GPU busy {busy:.3} ms)"
    );
    let _ = writeln!(
        h,
        "  T1 memoization: {}",
        if a.t1.frames.is_empty() {
            "pending (hook)".to_string()
        } else {
            "see T1 section".to_string()
        }
    );
    let t2: Vec<f64> = (0..nf.saturating_sub(1))
        .map(|fi| {
            ir.frame_nodes(fi)
                .filter(|&id| a.dead.dead[id] && ir.nodes[id].class().is_work())
                .map(|id| t.share_ms[id])
                .sum()
        })
        .collect();
    let _ = writeln!(
        h,
        "  T2 dead work: {:.3} ms (frames but the last; exact given the tape's spans)",
        mean(&t2)
    );
    let mut t3w1 = (f64::MAX, f64::MIN);
    let mut t3wmax = (f64::MAX, f64::MIN);
    let mut graph = (f64::MAX, f64::MIN);
    let wmax = o.sched.widths.iter().copied().max().unwrap_or(1);
    let drains: Vec<String> = title.keys().cloned().collect();
    for d in &drains {
        let base = title[d];
        let best = |w: usize| {
            model_avg
                .iter()
                .filter(|(k, _)| (k.0 == "levels" || k.0 == "async") && &k.1 == d && k.2 == w)
                .map(|(_, v)| v.0 / v.1 as f64)
                .fold(f64::MAX, f64::min)
        };
        let g1 = base - best(1);
        let g2 = base - best(wmax);
        t3w1 = (t3w1.0.min(g1), t3w1.1.max(g1));
        t3wmax = (t3wmax.0.min(g2), t3wmax.1.max(g2));
        for ((m, _, w, _), (sum, n)) in &model_avg {
            if m == "graph" && *w == wmax {
                let g = base - sum / *n as f64;
                graph = (graph.0.min(g), graph.1.max(g));
            }
        }
    }
    if !drains.is_empty() {
        let _ = writeln!(
            h,
            "  T3 scheduling vs title order (model; drain {} us): {:.3}..{:.3} ms serial per queue, {:.3}..{:.3} ms at width {wmax}; work-graph backend {:.3}..{:.3} ms; bound: critical path {crit_avg:.3} ms",
            drains.join("/"),
            t3w1.0,
            t3w1.1,
            t3wmax.0,
            t3wmax.1,
            graph.0,
            graph.1
        );
    }
    let t4: Vec<f64> = a.loc.iter().map(|f| f.est_saved_ms).collect();
    let _ = writeln!(
        h,
        "  T4 L2 locality: {:.4} ms DRAM read time (estimate, bandwidth-bound upper bound)",
        mean(&t4)
    );
    let _ = writeln!(
        h,
        "  structure guard: exact/modulo-args/programs misses {:?} of {} consecutive pairs ({:?} keeping the last {})",
        st.misses,
        nf.saturating_sub(1),
        st.misses_keep,
        structure::KEEP
    );
    s = format!("{h}\n{s}");

    if !ir.warnings.is_empty() {
        let _ = writeln!(s, "\nwarnings ({}):", ir.warnings.len());
        for w in ir.warnings.iter().take(20) {
            let _ = writeln!(s, "  {w}");
        }
    }

    if let Some(out) = out {
        std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
        let w = |name: &str, body: &str| {
            std::fs::write(out.join(name), body).map_err(|e| format!("{name}: {e}"))
        };
        w("report.txt", &s)?;
        w("t2_frames.csv", &t2rows)?;
        w("t3_frames.csv", &t3f)?;
        w("t3_models.csv", &t3m)?;
        w("t4_classes.csv", &t4c)?;
        w("t4_edges.csv", &t4e)?;
        w("structure.csv", &stc)?;
        w("warnings.txt", &ir.warnings.join("\n"))?;
        w("nodes.csv", &nodes_csv(a))?;
    }
    Ok(s)
}

fn nodes_csv(a: &Analysis) -> String {
    let ir = &a.ir;
    let mut level = vec![usize::MAX; ir.nodes.len()];
    for fs in &a.sched {
        for (k, &id) in fs.nodes.iter().enumerate() {
            level[id] = fs.node_level[k];
        }
    }
    let mut s = String::from(
        "frame,node,queue,list,i,kind,class,programs,src,u,dur_us,share_ms,measured,level,raw_in,raw_in_cross_frame,t2_dead,t2_first_order,t2_dead_bytes,t2_write_bytes,t2_overwritten_by\n",
    );
    for n in &ir.nodes {
        if matches!(n.class(), Class::Host | Class::Present) {
            continue;
        }
        let raw: Vec<_> = ir.preds[n.id]
            .iter()
            .map(|&e| ir.edges[e as usize])
            .filter(|e| e.dep == Dep::Raw)
            .collect();
        let killers = if a.dead.dead[n.id] {
            dead::killers(ir, n.id)
                .iter()
                .take(4)
                .map(|k| k.to_string())
                .collect::<Vec<_>>()
                .join(" ")
        } else {
            String::new()
        };
        let _ = writeln!(
            s,
            "{},{},{},{},{},{},{},{},{},{},{:.3},{:.6},{},{},{},{},{},{},{},{},{}",
            ir.frames[n.frame].f,
            n.id,
            n.queue().name(),
            n.list,
            n.i,
            csv_field(&n.kind),
            n.class().name(),
            csv_field(&n.progs.join("+")),
            n.src,
            n.u,
            a.timing.dur_us[n.id],
            a.timing.share_ms[n.id],
            a.timing.measured[n.id],
            if level[n.id] == usize::MAX {
                String::new()
            } else {
                level[n.id].to_string()
            },
            raw.len(),
            raw.iter().filter(|e| e.cross_frame).count(),
            a.dead.dead[n.id],
            a.dead.first_order[n.id],
            a.dead.dead_bytes[n.id],
            a.dead.write_bytes[n.id],
            killers
        );
    }
    s
}
