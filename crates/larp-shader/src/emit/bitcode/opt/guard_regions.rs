//! [`GUARD_REGIONS`](super::GUARD_REGIONS): guarded runs as branches.
//!
//! Where the console compiler left out the `s_cbranch_execz` over a short
//! `if` (it runs the body with EXEC cleared instead), the lowering keeps the
//! body's instructions in line, each register write a `select` between its
//! result and the register's old value on the lane's EXEC bit. Every lane
//! then does the body's work, and each result costs a `select` more.
//!
//! `guard_regions` gives such a body back its `if`: in a block, the selects on
//! one condition, together with the instructions only they (on the side the
//! condition picks) and each other read, move into a block of their own that
//! only lanes where the condition holds enter. The selects become phis of the
//! join, between what the region made and what the lanes that skipped it keep;
//! a use inside the region of one of them reads the side it picks there. Only
//! arithmetic, compares, selects, casts, parts of results, addresses and
//! `dx.op` calls with no effect that read no other lane and no place move (no
//! derivative, no interpolation at a place, no memory read, no handle); what
//! they compute is the same wherever it runs, and the lanes that skip the
//! region never used it.

use std::collections::{HashMap, HashSet};

use super::super::{Module, Op, Term, V, for_each_operand};
use super::{Effect, map_operands, successors};

/// Fewest instructions doing work (not casts or parts of results) a region must take out of
/// the lanes that skip it: below that, the branch costs about what the selects did.
const MIN_WORK: usize = 6;
/// Rounds of [`Module::guard_regions`] (each takes at most one region out of a block).
const ROUNDS: usize = 8;

/// Where an instruction is read.
#[derive(Default, Clone)]
struct Uses {
    /// (reader, operand index in `for_each_operand` order) for readers in its own block's body.
    body: Vec<(u32, usize)>,
    /// Read by a phi, a terminator or an instruction of another block.
    outside: bool,
}

/// What [`Module::region`] found.
struct Region {
    cond: V,
    /// The region runs where `cond` is this.
    when: bool,
    /// Index in the block's body of the last joining select.
    last: usize,
    /// The selects that become the join's phis, in block order.
    joins: Vec<u32>,
    /// The instructions that move into the region, in block order.
    region: Vec<u32>,
    work: usize,
}

impl Module {
    /// Turns runs of selects on one condition, and the work only they read, into a branch
    /// and a join ([`GUARD_REGIONS`](super::GUARD_REGIONS)).
    pub(super) fn guard_regions(&mut self) -> bool {
        let effects = self.effects();
        let movable_call: Vec<bool> = self
            .funcs
            .iter()
            .zip(&effects)
            .map(|(f, e)| {
                let Some(name) = f.name.strip_prefix("dx.op.") else {
                    return false;
                };
                *e == Effect::Pure
                    && ![
                        "deriv",
                        "eval",
                        "quad",
                        "wave",
                        "calculateLOD",
                        "isHelperLane",
                        "attributeAtVertex",
                        "createHandle",
                        "annotateHandle",
                    ]
                    .iter()
                    .any(|p| name.starts_with(p))
            })
            .collect();
        let mut changed = false;
        for _ in 0..ROUNDS {
            let reached = self.reached();
            let mut block_of = vec![usize::MAX; self.insts.len()];
            for (b, blk) in self.blocks.iter().enumerate() {
                for &id in blk.phis.iter().chain(&blk.body) {
                    block_of[id as usize] = b;
                }
            }
            let mut uses: HashMap<u32, Uses> = HashMap::new();
            for (b, blk) in self.blocks.iter().enumerate() {
                for &id in &blk.phis {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v {
                            uses.entry(u).or_default().outside = true;
                        }
                    });
                }
                for &id in &blk.body {
                    let mut k = 0;
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v {
                            let e = uses.entry(u).or_default();
                            if block_of[u as usize] == b {
                                e.body.push((id, k));
                            } else {
                                e.outside = true;
                            }
                        }
                        k += 1;
                    });
                }
                if let Some(Term::CondBr(V::Inst(c), _, _)) = blk.term {
                    uses.entry(c).or_default().outside = true;
                }
            }
            let mut round = false;
            for b in 0..self.blocks.len() {
                if !reached[b] {
                    continue;
                }
                if let Some(r) = self.best_region(b, &uses, &movable_call) {
                    self.make_region(b, r);
                    round = true;
                }
            }
            changed |= round;
            if !round {
                break;
            }
        }
        changed
    }

    /// The region of block `b` that takes the most work out of the lanes that skip it, if
    /// that is worth a branch.
    fn best_region(
        &self,
        b: usize,
        uses: &HashMap<u32, Uses>,
        movable_call: &[bool],
    ) -> Option<Region> {
        let mut by_cond: HashMap<u32, usize> = HashMap::new();
        for &id in &self.blocks[b].body {
            if let Op::Select(V::Inst(c), _, _) = self.insts[id as usize].op {
                *by_cond.entry(c).or_default() += 1;
            }
        }
        let mut conds: Vec<u32> = by_cond
            .into_iter()
            .filter(|&(_, n)| n >= 2)
            .map(|(c, _)| c)
            .collect();
        conds.sort_unstable();
        let mut best: Option<Region> = None;
        for c in conds {
            for when in [true, false] {
                let Some(r) = self.region(b, V::Inst(c), when, uses, movable_call) else {
                    continue;
                };
                if best.as_ref().is_none_or(|x| r.work > x.work) {
                    best = Some(r);
                }
            }
        }
        best.filter(|r| r.work >= MIN_WORK)
    }

    /// The region of block `b` for the selects on `c`, run where `c` is `when`: the largest
    /// set of joining selects and moved instructions that keeps every value made before it
    /// is read.
    fn region(
        &self,
        b: usize,
        c: V,
        when: bool,
        uses: &HashMap<u32, Uses>,
        movable_call: &[bool],
    ) -> Option<Region> {
        let body = &self.blocks[b].body;
        let pos: HashMap<u32, usize> = body.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        // (operand index of the side the condition picks in the region: 0 is the condition)
        let side = if when { 1 } else { 2 };
        let mut joined: Vec<bool> = body
            .iter()
            .map(|&id| matches!(self.insts[id as usize].op, Op::Select(s, _, _) if s == c))
            .collect();
        let mut moved: Vec<bool> = body
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                let inst = &self.insts[id as usize];
                !joined[i]
                    && !self.is_void(inst.ty)
                    && match &inst.op {
                        Op::Bin(..)
                        | Op::Cast(..)
                        | Op::Cmp(..)
                        | Op::Select(..)
                        | Op::Extract(..)
                        | Op::Gep(..) => true,
                        Op::Call(f, _) => movable_call[*f as usize],
                        _ => false,
                    }
            })
            .collect();
        loop {
            let last = (0..body.len()).rev().find(|&i| joined[i])?;
            let mut again = false;
            for i in 0..body.len() {
                let id = body[i];
                let u = uses.get(&id);
                if joined[i] {
                    // read after the join, in the region, or by another select that joins
                    let ok = u.is_none_or(|u| {
                        u.body.iter().all(|&(r, _)| {
                            let at = pos[&r];
                            at > last || moved[at] || joined[at]
                        })
                    });
                    if !ok {
                        joined[i] = false;
                        again = true;
                    }
                }
                if moved[i] {
                    // read only in the region, or by a select that joins, on the side it picks
                    let ok = i < last
                        && u.is_some_and(|u| {
                            !u.outside
                                && u.body.iter().all(|&(r, k)| {
                                    let at = pos[&r];
                                    (moved[at] && at < last) || (joined[at] && k == side)
                                })
                        });
                    if !ok {
                        moved[i] = false;
                        again = true;
                    }
                }
            }
            if again {
                continue;
            }
            let work = (0..body.len())
                .filter(|&i| moved[i])
                .filter(|&i| {
                    !matches!(
                        self.insts[body[i] as usize].op,
                        Op::Cast(..) | Op::Extract(..)
                    )
                })
                .count();
            let joins: Vec<u32> = (0..body.len())
                .filter(|&i| joined[i])
                .map(|i| body[i])
                .collect();
            let region: Vec<u32> = (0..body.len())
                .filter(|&i| moved[i])
                .map(|i| body[i])
                .collect();
            return (!region.is_empty()).then_some(Region {
                cond: c,
                when,
                last,
                joins,
                region,
                work,
            });
        }
    }

    fn make_region(&mut self, b: usize, r: Region) {
        let then = self.new_block();
        let join = self.new_block();
        let body = std::mem::take(&mut self.blocks[b].body);
        let in_region: HashSet<u32> = r.region.iter().copied().collect();
        // each joining select's (picked side, other side)
        let joins: HashMap<u32, (V, V)> = r
            .joins
            .iter()
            .map(|&s| {
                let Op::Select(_, t, f) = self.insts[s as usize].op else {
                    unreachable!()
                };
                (s, if r.when { (t, f) } else { (f, t) })
            })
            .collect();
        // A joining select is its picked side in the region, and its other side where the
        // region is skipped, through the joining selects it reads.
        let inside = |mut v: V| {
            while let V::Inst(i) = v
                && let Some(&(p, _)) = joins.get(&i)
            {
                v = p;
            }
            v
        };
        let outside = |mut v: V| {
            while let V::Inst(i) = v
                && let Some(&(_, o)) = joins.get(&i)
            {
                v = o;
            }
            v
        };
        let (mut head, mut tail) = (Vec::new(), Vec::new());
        for (i, &id) in body.iter().enumerate() {
            if in_region.contains(&id) || joins.contains_key(&id) {
                continue;
            }
            if i < r.last {
                head.push(id);
            } else {
                tail.push(id);
            }
        }
        for &id in &r.region {
            map_operands(&mut self.insts[id as usize].op, inside);
        }
        for &s in &r.joins {
            let (p, o) = joins[&s];
            self.insts[s as usize].op = Op::Phi(vec![(inside(p), then), (outside(o), b)]);
        }
        let term = self.blocks[b].term.take();
        for &s in successors(term).iter() {
            for k in 0..self.blocks[s].phis.len() {
                let p = self.blocks[s].phis[k];
                if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                    for x in inc.iter_mut().filter(|x| x.1 == b) {
                        x.1 = join;
                    }
                }
            }
        }
        let (t, f) = if r.when { (then, join) } else { (join, then) };
        self.blocks[b].body = head;
        self.blocks[b].term = Some(Term::CondBr(r.cond, t, f));
        self.blocks[then].body = r.region;
        self.blocks[then].term = Some(Term::Br(join));
        self.blocks[join].phis = r.joins;
        self.blocks[join].body = tail;
        self.blocks[join].term = term;
    }
}
