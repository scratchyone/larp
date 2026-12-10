//! bench <corpus> <outdir> <selector>...: today's translation against the
//! mid-level IR's, per program, as one TSV row each (`<outdir>/bench.tsv`).
//!
//! A selector is a hash prefix, `cs` (every compute program) or
//! `every:<n>` (every n-th container of any stage). For each program: the
//! module today's clean-up makes; the mid-level IR's lowering of it in
//! `Size` and `Pressure` modes, each held to larp-shader's CPU interpreter
//! (`SEEDS` seeds, 16 by default, x 3 input widths: the records must be
//! equal) and structural verifier; the `Auto` pick written as the
//! container; SPIR-V of the scalar and the vector tree; larp-spirv's SPIR-V.
use std::io::Write;

use larp_midir::bridge::{self, Bridge, Hook, RunRecord};
use larp_midir::{Mode, live};

const NARROW: [u64; 3] = [!0, 0xff, 0x3];
const LIMIT: usize = 200_000;

fn records(b: &Bridge<'_>, seeds: u64) -> Vec<RunRecord> {
    let mut out = Vec::new();
    for s in 0..seeds {
        for &n in &NARROW {
            let mut r = b.record(0x5eed_0000 + s, LIMIT, n);
            if !r.finished {
                // a long loop: give it ten times the blocks
                r = b.record(0x5eed_0000 + s, LIMIT * 10, n);
            }
            r.steps = 0;
            out.push(r);
        }
    }
    out
}

/// Whether two runs agree: equal records, or, where the block limit cut one
/// or both, every effect the shorter one made the longer one made the same
/// (the last entry is the final memory, left out).
fn agree(x: &RunRecord, y: &RunRecord) -> bool {
    if x == y {
        return true;
    }
    if x.finished && y.finished {
        return false;
    }
    let (a, b) = if x.effects.len() <= y.effects.len() { (x, y) } else { (y, x) };
    let n = a.effects.len().saturating_sub(1);
    a.effects[..n] == b.effects[..n] && (!a.finished)
}

/// Instructions of the module's functions (OpFunction..OpFunctionEnd).
fn fn_insts(words: &[u32]) -> usize {
    let Some(ins) = larp_spirv::builder::instructions(words) else { return 0 };
    let mut inside = false;
    let mut n = 0;
    for (op, _) in ins {
        if op == 54 {
            inside = true;
        }
        if inside {
            n += 1;
        }
        if op == 56 {
            inside = false;
        }
    }
    n
}

#[derive(Default)]
struct St {
    on: bool,
    seeds: u64,
    cols: Vec<(String, String)>,
    threads: [u32; 3],
    spv: Vec<(String, Vec<u32>)>,
}

impl St {
    fn put(&mut self, k: &str, v: impl ToString) {
        self.cols.push((k.into(), v.to_string()));
    }
}

struct H(std::rc::Rc<std::cell::RefCell<St>>);

impl Hook for H {
    fn before_clean_up(&mut self, _b: &mut Bridge<'_>) {}
    fn after_clean_up(&mut self, b: &mut Bridge<'_>) {
        let mut st = self.0.borrow_mut();
        if !st.on {
            return;
        }
        st.on = false;
        let seeds = st.seeds;
        let s0 = b.snapshot();
        let (orig_i, orig_b) = (s0.insts.clone(), s0.blocks.clone());
        if std::env::var_os("DUMPDIR").is_some() {
            std::fs::write("before.ll", larp_midir::dump::module(&s0)).unwrap();
        }
        let base_insts = b.reached_insts();
        let base_peak = b.peak_live();
        let base_fp = live::peak(&s0);
        let before = records(b, seeds);
        st.put("base_insts", base_insts);
        st.put("base_peak_dw", base_peak.1);
        st.put("base_fieldpeak_dw", base_fp.1);
        st.put("finished", before.iter().filter(|r| r.finished).count());
        let mut kept = None;
        for (name, mode) in [("size", Mode::Size), ("pressure", Mode::Pressure)] {
            b.replace_code(orig_i.clone(), orig_b.clone());
            let t = std::time::Instant::now();
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| larp_midir::run(b, mode)))
                .unwrap_or_else(|_| Err("panicked".into()));
            let ms = t.elapsed().as_secs_f64() * 1e3;
            match r {
                Err(e) => {
                    st.put(&format!("{name}_err"), e.replace('\t', " "));
                }
                Ok((o, _)) => {
                    let after = records(b, seeds);
                    if std::env::var_os("DUMPDIR").is_some() && mode == Mode::Size {
                        std::fs::write("after.ll", larp_midir::dump::module(&b.snapshot())).unwrap();
                        std::fs::write("tree.txt", larp_midir::dump::tree(o.scalar.as_ref().expect("tree"))).unwrap();
                    }
                    let same = before.iter().zip(&after).filter(|(x, y)| x == y).count();
                    // a run the block limit cut is compared up to the cut
                    let cut = before.iter().zip(&after).filter(|(x, y)| x != y && (!x.finished || !y.finished)).count();
                    let agreed = before.iter().zip(&after).filter(|(x, y)| agree(x, y)).count();
                    st.put(&format!("{name}_cut"), cut);
                    st.put(&format!("{name}_agree"), format!("{agreed}/{}", before.len()));
                    if std::env::var_os("DIFFDBG").is_some() {
                        for (k, (x, y)) in before.iter().zip(&after).enumerate() {
                            if x != y {
                                let first = x.effects.iter().zip(&y.effects).position(|(p, q)| p != q);
                                eprintln!(
                                    "{name} run {k}: finished {} -> {}, effects {} -> {}, first diff {first:?}, lanes {} -> {}, zdiv {} -> {}",
                                    x.finished, y.finished, x.effects.len(), y.effects.len(), x.lanes.len(), y.lanes.len(), x.zero_divisions, y.zero_divisions
                                );
                                if let Some(i) = first {
                                    eprintln!("   {:?}\n   {:?}", x.effects[i], y.effects[i]);
                                }
                                if let Some(j) = x.lanes.iter().zip(&y.lanes).position(|(p, q)| p != q) {
                                    eprintln!("   lane {j}: {:?}\n   lane {j}: {:?}", x.lanes[j], y.lanes[j]);
                                }
                            }
                        }
                    }
                    st.put(&format!("{name}_insts"), b.reached_insts());
                    st.put(&format!("{name}_peak_dw"), b.peak_live().1);
                    st.put(&format!("{name}_fieldpeak_dw"), live::peak(&b.snapshot()).1);
                    st.put(&format!("{name}_equal"), format!("{same}/{}", before.len()));
                    st.put(&format!("{name}_verify"), b.verify().map_or_else(|f| format!("{} faults", f.len()), |_| "ok".into()));
                    st.put(&format!("{name}_ms"), format!("{ms:.1}"));
                    if mode == Mode::Size {
                        let s = &o.structure;
                        for (k, v) in [("blocks", s.blocks), ("ifs", s.ifs), ("loops", s.loops), ("breaks", s.breaks), ("continues", s.continues), ("returns", s.returns), ("joins", s.join_flags), ("multi_exit_loops", s.multi_exit_loops)] {
                            st.put(k, v);
                        }
                        let v = &o.vector;
                        st.put("lane_ops", v.lane_ops);
                        st.put("vectorized", v.vectorized);
                        st.put("vec2", v.widths[2]);
                        st.put("vec3", v.widths[3]);
                        st.put("vec4", v.widths[4]);
                        let d = &o.idioms;
                        for (k, x) in [
                            ("dot2", d.dots[2]),
                            ("dot3", d.dots[3]),
                            ("dot4", d.dots[4]),
                            ("matrix_rows", d.matrix_rows),
                            ("normalizes", d.normalizes),
                            ("cross_lanes", d.cross_lanes),
                            ("lerps", d.lerps),
                            ("clamps", d.clamps),
                            ("saturates", d.saturates),
                            ("bfe", d.bfe),
                            ("bfi", d.bfi),
                            ("addresses", d.addresses),
                            ("f16_unpack_pairs", d.f16_unpack_pairs),
                            ("f16_pack_pairs", d.f16_pack_pairs),
                            ("uniform_values", d.uniform_values),
                            ("values", d.values),
                            ("redundant_lane_reads", d.redundant_lane_reads),
                            ("uniform_branches", d.uniform_branches),
                            ("branches", d.branches),
                        ] {
                            st.put(k, x);
                        }
                        let th = st.threads;
                        for (sname, tree) in [("scalar", o.scalar.as_ref()), ("vector", o.vector_tree.as_ref())] {
                            match std::panic::catch_unwind(|| larp_midir::spirv::lower(tree.expect("tree"), th)).unwrap_or_else(|_| Err("panicked".into())) {
                                Ok((w, s2)) => {
                                    st.put(&format!("spv_{sname}_insts"), fn_insts(&w));
                                    st.put(&format!("spv_{sname}_vector_results"), s2.vector_insts);
                                    st.put(&format!("spv_{sname}_approx"), s2.approximations);
                                    st.spv.push((sname.into(), w));
                                }
                                Err(e) => st.put(&format!("spv_{sname}_err"), e.replace('\t', " ")),
                            }
                        }
                    } else {
                        st.put("rematerialized", o.passes.rematerialized);
                    }
                    kept = Some(());
                }
            }
        }
        // the Auto pick is what the container gets
        if kept.is_some() {
            b.replace_code(orig_i, orig_b);
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| larp_midir::run(b, Mode::Auto))).unwrap_or_else(|_| Err("panicked".into())) {
                Ok((_, m)) => {
                    let after = records(b, seeds);
                    let same = before.iter().zip(&after).filter(|(x, y)| x == y).count();
                    st.put("auto", format!("{m:?}"));
                    st.put("auto_insts", b.reached_insts());
                    st.put("auto_fieldpeak_dw", live::peak(&b.snapshot()).1);
                    st.put("auto_equal", format!("{same}/{}", before.len()));
                    st.put("auto_verify", b.verify().map_or_else(|f| format!("{} faults", f.len()), |_| "ok".into()));
                }
                Err(e) => st.put("auto_err", e),
            }
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    larp_shader::emit::set_host_max_wave(32);
    larp_shader::emit::set_host_nvidia(true);
    larp_shader::emit::set_host_hw_f16_rtz(true);
    larp_shader::emit::set_host_native16(true);
    let bytes = std::fs::read(&a[1]).unwrap();
    let out = std::path::PathBuf::from(&a[2]);
    std::fs::create_dir_all(&out).unwrap();
    let sel = &a[3..];
    let every: Option<usize> = sel.iter().find_map(|s| s.strip_prefix("every:").and_then(|n| n.parse().ok()));
    let all_cs = sel.iter().any(|s| s == "cs");
    let write = std::env::var_os("NOWRITE").is_none();
    let shard: Option<(usize, usize)> = std::env::var("SHARD").ok().and_then(|s| {
        let (a, b) = s.split_once('/')?;
        Some((a.parse().ok()?, b.parse().ok()?))
    });
    let seeds: u64 = std::env::var("SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(16);
    let st = std::rc::Rc::new(std::cell::RefCell::new(St::default()));
    let mut hook: Box<dyn Hook> = Box::new(H(st.clone()));
    let mut seen = std::collections::HashSet::new();
    let name = std::env::var("SHARD").map_or("bench.tsv".to_string(), |s| format!("bench-{}.tsv", s.replace('/', "of")));
    let mut tsv = std::fs::File::create(out.join(name)).unwrap();
    let mut header = false;
    let mut o = 8;
    let mut k = 0usize;
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        let raw = &bytes[o..o + n];
        o += n;
        let h = format!("{:016x}", u64::from_be_bytes(blake3::hash(raw).as_bytes()[..8].try_into().unwrap()));
        if !seen.insert(h.clone()) {
            continue;
        }
        k += 1;
        let named = sel.iter().any(|p| p.len() >= 6 && h.starts_with(p.as_str()));
        let picked = named || every.is_some_and(|e| k % e == 0);
        let native = larp_shader::Container::parse(raw)
            .ok()
            .and_then(|c| c.part(larp_shader::FourCC::DXIL).map(|d| d.data.to_vec()))
            .and_then(|d| larp_shader::native_programs(&d).ok());
        let cs = native.as_ref().and_then(|p| p.iter().find_map(|n| match &n.io {
            larp_shader::native::StageIo::Cs(cs) => Some(cs.threads),
            _ => None,
        }));
        if !(picked || all_cs && cs.is_some()) {
            continue;
        }
        // SHARD=i/n: only every n-th picked program, from the i-th
        if let Some((i, n)) = shard
            && (k / every.unwrap_or(1)) % n != i
        {
            continue;
        }
        let base = larp_shader::emit::translate(raw);
        let Ok(base) = base else { continue };
        {
            let mut s = st.borrow_mut();
            s.on = true;
            s.seeds = seeds;
            s.cols.clear();
            s.threads = cs.unwrap_or([1, 1, 1]);
            s.put("hash", &h);
            s.put("stage", format!("{:?}", base.stage));
        }
        let base_spv = if cs.is_some() { Some(larp_spirv::compute(raw)) } else { None };
        let (r, back) = bridge::with_hook(hook, || larp_shader::emit::translate(raw));
        hook = back;
        let mut s = st.borrow_mut();
        match &r {
            Ok(m) => {
                if write {
                    std::fs::write(out.join(format!("{h}.base.dxil")), &base.dxil).unwrap();
                    std::fs::write(out.join(format!("{h}.midir.dxil")), &m.dxil).unwrap();
                }
            }
            Err(e) => s.put("translate_err", e.to_string().replace('\t', " ")),
        }
        for (name, w) in std::mem::take(&mut s.spv) {
            if write {
                let b: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(out.join(format!("{h}.midir-{name}.spv")), b).unwrap();
            }
        }
        match &base_spv {
            Some(Ok(sp)) => {
                s.put("larp_spirv_insts", fn_insts(&sp.words));
                if write {
                    let b: Vec<u8> = sp.words.iter().flat_map(|x| x.to_le_bytes()).collect();
                    std::fs::write(out.join(format!("{h}.larp-spirv.spv")), b).unwrap();
                }
            }
            Some(Err(e)) => s.put("larp_spirv_refused", e.to_string().replace('\t', " ")),
            None => {}
        }
        if !header {
            // a fixed set of columns: the first full row's
            header = true;
        }
        let row: Vec<String> = s.cols.iter().map(|(k, v)| format!("{k}={v}")).collect();
        writeln!(tsv, "{}", row.join("\t")).unwrap();
        println!("{}", row.join(" "));
    }
}
