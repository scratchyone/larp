//! Loop-invariant code motion over the finished body (HOME-3183), for what larp-shader's
//! clean-up leaves in loops: its LICM is in the mesh/pixel pass set only (`MESH_PSO_OPT`),
//! so compute programs keep invariant address math, handles and reads inside their loops.
//!
//! An instruction moves to the loop's preheader when every operand is defined outside the
//! loop or is itself moved, and it is one of:
//! - pure arithmetic (binary, cast, compare, select, extract). Division and remainder
//!   move only from blocks that run on every trip (they may trap when speculated);
//! - a read call (`dx.op` loads, handle creation and annotation, system values) from a
//!   block that dominates every latch and every exit of the loop (it runs whenever the
//!   loop is entered), in a loop with no write, atomic, barrier or cross-lane op, behind a
//!   preheader that jumps only to the header (no read where the original made none).
//!
//! Values are unchanged (the same op on the same operands), so the result is exact; with
//! no write or barrier in the loop, a read sees the same memory on every trip under
//! D3D12's memory model. Each loop is kept only if the most 32-bit registers live at once
//! (`Bridge::peak_live`) does not grow (HOME-2943: unbounded hoisting costs registers).
//! Programs with a discard keep their body (the §4.1 slice stays as the reference's).

use std::collections::HashSet;

use larp_shader::emit::decomp_bridge::{BlockDef, Bridge, InstDef, OpDef, Snapshot, TermDef, Val};

use crate::shrink::{dominators, operands, targets};

/// What [`run`] did.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Licm {
    pub loops: usize,
    pub loops_kept: usize,
    pub moved_alu: usize,
    pub moved_reads: usize,
    pub refused_pressure: usize,
}

const READS: [&str; 10] = [
    "dx.op.rawBufferLoad",
    "dx.op.bufferLoad",
    "dx.op.cbufferLoadLegacy",
    "dx.op.textureLoad",
    "dx.op.createHandle",
    "dx.op.annotateHandle",
    "dx.op.loadInput",
    "dx.op.threadId",
    "dx.op.groupId",
    "dx.op.flattenedThreadIdInGroup",
];

fn is_read(name: &str) -> bool {
    READS.iter().any(|r| name.starts_with(r)) || name.starts_with("dx.op.threadIdInGroup")
}

/// Anything that writes, orders or depends on other lanes.
fn is_barrier_like(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    ["store", "atomic", "barrier", "wave", "quad", "discard", "derivative", "deriv", "emit", "set"].iter().any(|k| n.contains(k))
}

/// Runs on `br`'s body; returns what moved.
pub fn run(br: &mut Bridge<'_>) -> Licm {
    let mut out = Licm::default();
    if crate::shrink::has_slice_roots(br) {
        return out;
    }
    let mut peak = br.peak_live().1;
    let mut s = br.snapshot();
    // Headers in a fixed order; each loop is tried once, on the body the earlier ones left.
    let headers = loops(&s.blocks).into_iter().map(|l| l.0).collect::<Vec<_>>();
    for h in headers {
        let Some(l) = loops(&s.blocks).into_iter().find(|l| l.0 == h) else { continue };
        out.loops += 1;
        let Some((insts, blocks, alu, reads)) = hoist(&s, &l) else { continue };
        let saved = (s.insts.clone(), s.blocks.clone());
        br.replace_code(insts.clone(), blocks.clone());
        let now = br.peak_live().1;
        if now > peak || br.verify().is_err() {
            br.replace_code(saved.0, saved.1);
            out.refused_pressure += usize::from(now > peak);
            continue;
        }
        peak = now;
        s.insts = insts;
        s.blocks = blocks;
        out.loops_kept += 1;
        out.moved_alu += alu;
        out.moved_reads += reads;
    }
    out
}

/// (header, blocks of the loop, latches) for each natural loop, merged per header.
fn loops(blocks: &[BlockDef]) -> Vec<(usize, HashSet<usize>, Vec<usize>)> {
    let n = blocks.len();
    let (idom, _) = dominators(blocks);
    let dominates = |a: usize, mut b: usize| {
        for _ in 0..=n {
            if a == b {
                return true;
            }
            if b >= n || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        }
        false
    };
    let mut preds = vec![Vec::new(); n];
    for (b, bd) in blocks.iter().enumerate() {
        for t in targets(&bd.term) {
            if t < n {
                preds[t].push(b);
            }
        }
    }
    let mut out: Vec<(usize, HashSet<usize>, Vec<usize>)> = Vec::new();
    for (b, bd) in blocks.iter().enumerate() {
        for h in targets(&bd.term) {
            if h >= n || !dominates(h, b) {
                continue;
            }
            let mut body: HashSet<usize> = HashSet::from([h]);
            let mut stack = vec![b];
            while let Some(x) = stack.pop() {
                if body.insert(x) {
                    stack.extend(preds[x].iter().copied());
                }
            }
            match out.iter_mut().find(|l| l.0 == h) {
                Some(l) => {
                    l.1.extend(body);
                    l.2.push(b);
                }
                None => out.push((h, body, vec![b])),
            }
        }
    }
    out
}

type Hoisted = (Vec<InstDef>, Vec<BlockDef>, usize, usize);

fn hoist(s: &Snapshot, (h, body, latches): &(usize, HashSet<usize>, Vec<usize>)) -> Option<Hoisted> {
    let blocks = &s.blocks;
    let n = blocks.len();
    // The preheader: the one block outside the loop that enters it.
    let outside: Vec<usize> = (0..n).filter(|b| !body.contains(b) && targets(&blocks[*b].term).contains(h)).collect();
    let [pre] = outside[..] else { return None };
    let pre_only_enters = matches!(blocks[pre].term, Some(TermDef::Br(t)) if t == *h);
    let (idom, _) = dominators(blocks);
    let dominates = |a: usize, mut b: usize| {
        for _ in 0..=n {
            if a == b {
                return true;
            }
            if b >= n || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        }
        false
    };
    let exiting: Vec<usize> = body.iter().copied().filter(|&b| targets(&blocks[b].term).iter().any(|t| !body.contains(t))).collect();
    let every_trip = |b: usize| latches.iter().chain(&exiting).all(|&x| dominates(b, x));
    let name = |op: &OpDef| match op {
        OpDef::Call(f, _) => s.funcs.get(*f as usize).map(|f| f.name.as_str()),
        _ => None,
    };
    let mut block_of = vec![usize::MAX; s.insts.len()];
    for (b, bd) in blocks.iter().enumerate() {
        for &i in bd.phis.iter().chain(&bd.body) {
            block_of[i as usize] = b;
        }
    }
    let quiet = body.iter().all(|&b| {
        blocks[b].body.iter().all(|&i| {
            let op = &s.insts[i as usize].op;
            !matches!(op, OpDef::Store(..) | OpDef::AtomicRmw(..) | OpDef::CmpXchg(..)) && !name(op).is_some_and(is_barrier_like)
        })
    });
    // Body order: blocks in index order inside the loop, instructions in block order; the
    // moved list stays in discovery order, which is a dependency order.
    let mut order: Vec<usize> = body.iter().copied().collect();
    order.sort_unstable();
    let mut moved: Vec<u32> = Vec::new();
    let mut inv: HashSet<u32> = HashSet::new();
    let (mut alu, mut reads) = (0, 0);
    loop {
        let mut grew = false;
        for &b in &order {
            for &i in &blocks[b].body {
                if inv.contains(&i) {
                    continue;
                }
                let op = &s.insts[i as usize].op;
                let read = name(op).is_some_and(is_read);
                let ok_kind = match op {
                    OpDef::Bin(code, ..) if matches!(code, 3..=6) => every_trip(b),
                    OpDef::Bin(..) | OpDef::Cast(..) | OpDef::Cmp(..) | OpDef::Select(..) | OpDef::Extract(..) => true,
                    OpDef::Call(..) => read && quiet && pre_only_enters && every_trip(b),
                    _ => false,
                };
                if !ok_kind {
                    continue;
                }
                let mut ok = true;
                operands(op, |v| {
                    if let Val::Inst(j) = v
                        && body.contains(&block_of[j as usize])
                        && !inv.contains(&j)
                    {
                        ok = false;
                    }
                });
                if ok {
                    inv.insert(i);
                    moved.push(i);
                    if read {
                        reads += 1;
                    } else {
                        alu += 1;
                    }
                    grew = true;
                }
            }
        }
        if !grew {
            break;
        }
    }
    if moved.is_empty() {
        return None;
    }
    let mut nb = blocks.clone();
    for &b in &order {
        nb[b].body.retain(|i| !inv.contains(i));
    }
    nb[pre].body.extend(moved.iter().copied());
    Some((s.insts.clone(), nb, alu, reads))
}
