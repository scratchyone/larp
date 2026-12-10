//! Test support for the offline profile-guided search over a translation's
//! clean-up (`emit::pgo`): what the module about to be written did on the
//! CPU interpreter ([`interp`]) for a set of seeds, and what it costs by a
//! static proxy. [`observe`] is called on the module `Shader::finish`
//! writes, when this thread asked for it ([`ask`]).

use std::cell::RefCell;

use super::interp::run_narrow;
use super::{Module, Op, Term, TypeDef, V};

/// What to run the module with.
#[derive(Debug, Clone)]
pub(crate) struct Probe {
    pub seeds: u64,
    pub limit: usize,
    pub narrows: Vec<u64>,
}

/// One interpreter run: finished within the limit, the digest of its
/// effects (stores, calls with effects, final memory), and whether it
/// divided an integer by zero (undefined, so not comparable).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Run {
    pub narrow: u64,
    pub seed: u64,
    pub finished: bool,
    pub undefined: bool,
    pub digest: [u8; 32],
    pub steps: u64,
}

/// Static cost proxy of a module, as the driver writes it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Cost {
    /// Instructions of `main`: phis, body and terminators.
    pub insts: u32,
    pub blocks: u32,
    /// Peak of simultaneously live SSA values, in 32-bit units (i1 and
    /// handles 0, 16-bit 0.5, 64-bit 2): a proxy for vector registers.
    pub peak_live: f32,
    /// Buffer and texture reads (`rawBufferLoad`, `bufferLoad`,
    /// `textureLoad`, `sample*`, `textureGather*`).
    pub mem_loads: u32,
    /// `cbufferLoadLegacy`.
    pub cb_loads: u32,
    /// Stores and atomics to buffers and textures.
    pub mem_stores: u32,
    /// `barrier*` calls.
    pub barriers: u32,
    /// Wave and quad operations.
    pub wave_ops: u32,
    /// Floating-point compares (legacy-multiply zero guards among them).
    pub fcmps: u32,
    pub selects: u32,
}

/// What [`observe`] saw.
#[derive(Debug, Clone, Default)]
pub(crate) struct Seen {
    pub runs: Vec<Run>,
    pub cost: Cost,
    /// A run panicked (an instruction the interpreter does not model).
    pub interp_failed: Option<String>,
}

thread_local! {
    static ASK: RefCell<Option<Probe>> = const { RefCell::new(None) };
    static SEEN: RefCell<Option<Seen>> = const { RefCell::new(None) };
}

/// Asks [`observe`] to look at the modules written on this thread.
pub(crate) fn ask(p: Option<Probe>) {
    ASK.set(p);
    SEEN.set(None);
}

/// What the last module written on this thread did.
pub(crate) fn take() -> Option<Seen> {
    SEEN.take()
}

/// Called on every module `Shader::finish` writes; the last one of a
/// translation is the one it returns.
pub(crate) fn observe(m: &Module) {
    let Some(p) = ASK.with_borrow(Clone::clone) else {
        return;
    };
    let mut seen = Seen {
        cost: cost(m),
        ..Seen::default()
    };
    'all: for &narrow in &p.narrows {
        for seed in 0..p.seeds {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_narrow(m, seed, p.limit, narrow)
            }));
            match r {
                Ok(rec) => {
                    let mut h = blake3::Hasher::new();
                    for (k, args) in &rec.effects {
                        h.update(&k.to_le_bytes());
                        h.update(&(args.len() as u64).to_le_bytes());
                        for a in args {
                            h.update(&a.to_le_bytes());
                        }
                    }
                    seen.runs.push(Run {
                        narrow,
                        seed,
                        finished: rec.finished,
                        undefined: !rec.zero_divisions.is_empty(),
                        digest: *h.finalize().as_bytes(),
                        steps: rec.steps,
                    });
                }
                Err(e) => {
                    let what = e
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| e.downcast_ref::<&str>().map(|s| (*s).to_string()))
                        .unwrap_or_default();
                    seen.interp_failed = Some(what);
                    break 'all;
                }
            }
        }
    }
    SEEN.set(Some(seen));
}

fn width(m: &Module, i: u32) -> f32 {
    match &m.types[m.insts[i as usize].ty.0 as usize] {
        TypeDef::Int(1) | TypeDef::Void => 0.0,
        TypeDef::Int(8 | 16) | TypeDef::Half => 0.5,
        TypeDef::Int(32) | TypeDef::Float => 1.0,
        TypeDef::Int(64) | TypeDef::Double => 2.0,
        TypeDef::Int(_) => 1.0,
        // handles, `ResRet`/`CBufRet` aggregates (their extracts carry the
        // registers), pointers
        _ => 0.0,
    }
}

fn operands(op: &Op, out: &mut Vec<u32>) {
    let mut v = |x: &V| {
        if let V::Inst(i) = x {
            out.push(*i);
        }
    };
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            v(a);
            v(b);
        }
        Op::Cast(_, a) | Op::Extract(a, _) | Op::Load(a) => v(a),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            v(a);
            v(b);
            v(c);
        }
        Op::Call(_, args) => args.iter().for_each(v),
        Op::Gep(_, p, idx) => {
            v(p);
            idx.iter().for_each(v);
        }
        Op::Phi(_) => {}
    }
}

/// The static cost proxy of `m`.
pub(crate) fn cost(m: &Module) -> Cost {
    let mut c = Cost {
        blocks: m.blocks.len() as u32,
        ..Cost::default()
    };
    let n = m.insts.len();
    let mut defined_in = vec![usize::MAX; n];
    for (b, blk) in m.blocks.iter().enumerate() {
        for &i in blk.phis.iter().chain(&blk.body) {
            defined_in[i as usize] = b;
        }
    }
    let succ = |b: usize| -> Vec<usize> {
        match m.blocks[b].term {
            Some(Term::Br(t)) => vec![t],
            Some(Term::CondBr(_, t, f)) => vec![t, f],
            _ => vec![],
        }
    };
    let nb = m.blocks.len();
    // gen/kill per block; phi uses are live out of the incoming block
    let mut gen_: Vec<Vec<u32>> = vec![Vec::new(); nb];
    let mut kill: Vec<Vec<u32>> = vec![Vec::new(); nb];
    let mut phi_use: Vec<Vec<(usize, u32)>> = vec![Vec::new(); nb];
    let mut ops = Vec::new();
    for (b, blk) in m.blocks.iter().enumerate() {
        let mut killed = std::collections::HashSet::new();
        for &p in &blk.phis {
            c.insts += 1;
            if let Op::Phi(inc) = &m.insts[p as usize].op {
                for (v, from) in inc {
                    if let V::Inst(i) = v {
                        phi_use[b].push((*from, *i));
                    }
                }
            }
            killed.insert(p);
            kill[b].push(p);
        }
        for &i in &blk.body {
            c.insts += 1;
            let op = &m.insts[i as usize].op;
            ops.clear();
            operands(op, &mut ops);
            for &o in &ops {
                if defined_in[o as usize] != usize::MAX && !killed.contains(&o) {
                    gen_[b].push(o);
                }
            }
            match op {
                Op::Call(f, _) => {
                    let name = m.funcs[*f as usize].name.as_str();
                    let s = name.strip_prefix("dx.op.").unwrap_or(name);
                    if s.starts_with("rawBufferLoad")
                        || s.starts_with("bufferLoad")
                        || s.starts_with("textureLoad")
                        || s.starts_with("sample")
                        || s.starts_with("textureGather")
                    {
                        c.mem_loads += 1;
                    } else if s.starts_with("cbufferLoad") {
                        c.cb_loads += 1;
                    } else if s.starts_with("rawBufferStore")
                        || s.starts_with("bufferStore")
                        || s.starts_with("textureStore")
                        || s.starts_with("atomic")
                    {
                        c.mem_stores += 1;
                    } else if s.starts_with("barrier") {
                        c.barriers += 1;
                    } else if s.starts_with("wave") || s.starts_with("quad") {
                        c.wave_ops += 1;
                    }
                }
                Op::Cmp(p, _, _) if *p < 32 => c.fcmps += 1,
                Op::Select(..) => c.selects += 1,
                _ => {}
            }
            killed.insert(i);
            kill[b].push(i);
        }
        if let Some(Term::CondBr(V::Inst(i), _, _)) = blk.term {
            if defined_in[i as usize] != usize::MAX && !killed.contains(&i) {
                gen_[b].push(i);
            }
        }
        if blk.term.is_some() {
            c.insts += 1;
        }
    }
    // backward liveness to a fixpoint over bitsets
    let words = n.div_ceil(64);
    let set = |s: &mut Vec<u64>, i: u32| s[i as usize / 64] |= 1 << (i % 64);
    let mut gen_s = vec![vec![0u64; words]; nb];
    let mut kill_s = vec![vec![0u64; words]; nb];
    for b in 0..nb {
        for &i in &gen_[b] {
            set(&mut gen_s[b], i);
        }
        for &i in &kill[b] {
            set(&mut kill_s[b], i);
        }
    }
    // phi uses of block s coming from b, as bitsets per (s, b) folded into b's out
    let mut phi_out = vec![vec![0u64; words]; nb];
    for s in 0..nb {
        for &(from, i) in &phi_use[s] {
            if from < nb && defined_in[i as usize] != usize::MAX {
                set(&mut phi_out[from], i);
            }
        }
    }
    let mut live_in = vec![vec![0u64; words]; nb];
    let mut live_out = vec![vec![0u64; words]; nb];
    let succs: Vec<Vec<usize>> = (0..nb).map(succ).collect();
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..nb).rev() {
            let mut out = phi_out[b].clone();
            for &s in &succs[b] {
                for w in 0..words {
                    out[w] |= live_in[s][w];
                }
            }
            let inn: Vec<u64> = (0..words)
                .map(|w| gen_s[b][w] | (out[w] & !kill_s[b][w]))
                .collect();
            if out != live_out[b] || inn != live_in[b] {
                live_out[b] = out;
                live_in[b] = inn;
                changed = true;
            }
        }
    }
    let mut peak = 0f32;
    for (b, blk) in m.blocks.iter().enumerate() {
        let mut live = live_out[b].clone();
        let mut cur: f32 = (0..n as u32)
            .filter(|&i| live[i as usize / 64] >> (i % 64) & 1 != 0)
            .map(|i| width(m, i))
            .sum();
        let add = |live: &mut Vec<u64>, cur: &mut f32, i: u32| {
            if defined_in[i as usize] != usize::MAX && live[i as usize / 64] >> (i % 64) & 1 == 0 {
                live[i as usize / 64] |= 1 << (i % 64);
                *cur += width(m, i);
            }
        };
        if let Some(Term::CondBr(V::Inst(i), _, _)) = blk.term {
            add(&mut live, &mut cur, i);
        }
        peak = peak.max(cur);
        for &i in blk.body.iter().rev() {
            if live[i as usize / 64] >> (i % 64) & 1 != 0 {
                live[i as usize / 64] &= !(1 << (i % 64));
                cur -= width(m, i);
            }
            ops.clear();
            operands(&m.insts[i as usize].op, &mut ops);
            for &o in &ops {
                add(&mut live, &mut cur, o);
            }
            peak = peak.max(cur);
        }
    }
    c.peak_live = peak;
    c
}
