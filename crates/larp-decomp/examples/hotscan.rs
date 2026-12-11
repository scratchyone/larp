//! hotscan <dir-of-containers> [passes-hex]: what the optimising passes still leave in each
//! program, after the full clean-up: loop-invariant pure instructions and reads left
//! inside loops (natural loops of the finished body), and the peak of live values.
//! One TSV row per `<hash>.<stage>.container` in the directory.
use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;

use larp_shader::emit::decomp_bridge::{Bridge, Hook, OpDef, Snapshot, Val, with_hook};

fn title_end(views: u32) -> u32 {
    views - 2 - (1 << 17) - (1 << 18)
}

#[derive(Default, Clone)]
struct Scan {
    insts: usize,
    loops: usize,
    in_loops: usize,
    inv_alu: usize,
    inv_reads: usize,
    inv_reads_storefree: usize,
    reads_in_loops: usize,
    peak: (u32, u32),
}

struct H(Rc<RefCell<Option<Scan>>>);
impl Hook for H {
    fn before_clean_up(&mut self, _: &mut Bridge<'_>) {}
    fn after_clean_up(&mut self, br: &mut Bridge<'_>) {
        let s = br.snapshot();
        let mut sc = scan(&s);
        sc.insts = br.reached_insts();
        sc.peak = br.peak_live();
        *self.0.borrow_mut() = Some(sc);
    }
}

fn is_read(name: &str) -> bool {
    ["Load", "createHandle", "annotateHandle", "cbufferLoad", "bufferLoad", "textureLoad"].iter().any(|k| name.contains(k))
        && !name.contains("Store")
}

fn is_write(name: &str) -> bool {
    ["Store", "atomic", "Atomic", "barrier", "Barrier"].iter().any(|k| name.contains(k))
}

fn scan(s: &Snapshot) -> Scan {
    let blocks = &s.blocks;
    let n = blocks.len();
    let (idom, _rpo) = larp_decomp::shrink::dominators(blocks);
    let dominates = |a: usize, mut b: usize| {
        let mut guard = 0;
        loop {
            if a == b {
                return true;
            }
            if b >= n || idom[b] == usize::MAX || guard > n {
                return false;
            }
            b = idom[b];
            guard += 1;
        }
    };
    let mut preds = vec![Vec::new(); n];
    for (b, bd) in blocks.iter().enumerate() {
        for t in larp_decomp::shrink::targets(&bd.term) {
            preds[t].push(b);
        }
    }
    let mut block_of = vec![usize::MAX; s.insts.len()];
    for (b, bd) in blocks.iter().enumerate() {
        for &i in bd.phis.iter().chain(&bd.body) {
            block_of[i as usize] = b;
        }
    }
    let name_of = |op: &OpDef| -> Option<&str> {
        if let OpDef::Call(f, _) = op { s.funcs.get(*f as usize).map(|f| f.name.as_str()) } else { None }
    };
    let mut sc = Scan::default();
    let mut counted: HashSet<u32> = HashSet::new();
    for (b, bd) in blocks.iter().enumerate() {
        for h in larp_decomp::shrink::targets(&bd.term) {
            if !dominates(h, b) {
                continue;
            }
            sc.loops += 1;
            let mut body: HashSet<usize> = HashSet::from([h]);
            let mut stack = vec![b];
            while let Some(x) = stack.pop() {
                if body.insert(x) {
                    stack.extend(preds[x].iter().copied());
                }
            }
            let writes = body.iter().any(|&x| blocks[x].body.iter().any(|&i| name_of(&s.insts[i as usize].op).is_some_and(is_write)));
            let mut inv: HashSet<u32> = HashSet::new();
            loop {
                let mut grew = false;
                for &x in &body {
                    for &i in &blocks[x].body {
                        if inv.contains(&i) {
                            continue;
                        }
                        let op = &s.insts[i as usize].op;
                        let pure = match op {
                            OpDef::Bin(..) | OpDef::Cast(..) | OpDef::Cmp(..) | OpDef::Select(..) | OpDef::Extract(..) => true,
                            OpDef::Call(..) => name_of(op).is_some_and(is_read),
                            _ => false,
                        };
                        if !pure {
                            continue;
                        }
                        let mut ok = true;
                        larp_decomp::shrink::operands(op, |v| {
                            if let Val::Inst(j) = v
                                && body.contains(&block_of[j as usize])
                                && !inv.contains(&j)
                            {
                                ok = false;
                            }
                        });
                        if ok {
                            inv.insert(i);
                            grew = true;
                        }
                    }
                }
                if !grew {
                    break;
                }
            }
            for &x in &body {
                for &i in &blocks[x].body {
                    if !counted.insert(i) {
                        continue;
                    }
                    sc.in_loops += 1;
                    let read = name_of(&s.insts[i as usize].op).is_some_and(is_read);
                    sc.reads_in_loops += usize::from(read);
                    if inv.contains(&i) {
                        if read {
                            sc.inv_reads += 1;
                            sc.inv_reads_storefree += usize::from(!writes);
                        } else {
                            sc.inv_alu += 1;
                        }
                    }
                }
            }
        }
    }
    sc
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&a[1]);
    let passes = a.get(2).map_or(larp_shader::emit::bitcode::opt::ALL, |v| u64::from_str_radix(v.trim_start_matches("0x"), 16).unwrap());
    {
        use larp_shader::emit::*;
        set_host_max_wave(32);
        set_host_hw_f16_rtz(true);
        set_host_native16(true);
        set_host_nvidia(true);
        set_view_heap_limit(1_000_000 - 1);
        set_view_title_limit(title_end(1_000_000));
    }
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter_map(|n| n.strip_suffix(".container").map(str::to_owned))
        .collect();
    names.sort();
    println!("hash\tstage\tinsts\tloops\tin_loops\tinv_alu\tinv_reads\tinv_reads_storefree\treads_in_loops\tpeak_live");
    for name in names {
        let c = std::fs::read(dir.join(format!("{name}.container"))).unwrap();
        let (hash, stage) = name.split_once('.').unwrap();
        let k = Rc::new(RefCell::new(None));
        let kk = k.clone();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            larp_shader::emit::with_shader_opt(passes, || with_hook(Box::new(H(kk)), || larp_shader::emit::translate(&c)).0.is_ok())
        }));
        let Some(sc) = k.borrow_mut().take().filter(|_| r.unwrap_or(false)) else {
            println!("{hash}\t{stage}\tERR");
            continue;
        };
        println!(
            "{hash}\t{stage}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:?}",
            sc.insts, sc.loops, sc.in_loops, sc.inv_alu, sc.inv_reads, sc.inv_reads_storefree, sc.reads_in_loops, sc.peak
        );
    }
}
