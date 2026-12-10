//! Variants guarded on the card (`emit::spec::with_guards`): the finished program keeps its
//! body as it is and gains, per key, a copy of it in which the key's table constant dwords are
//! literals, cleaned up on its own, behind tests at entry of those dwords as the card reads
//! them (the same raw loads of the table's constant view the body makes, their addresses made
//! again from the same values). Each body ends the program, so whichever runs does exactly
//! what it would alone; the tests read constants a table names, the same for every lane, so
//! their branches are uniform over the wave. Nothing is cleaned up across the bodies: the plain
//! body is the plain translation instruction for instruction, and no value but the tests'
//! outcomes lives from the tests into a body.

use std::collections::{BTreeSet, HashMap};

use super::{Attr, Bin, Cast, Const, Global, Inst, Module, Op, Term, Ty, TypeDef, V, map_operands, pred, successors};
use crate::emit::spec::{GuardPaths, Guard, Read, worth_guarding};

/// Whether a `dx.op` function's result depends on other lanes (wave, quad and derivative
/// operations).
fn lane_dependent(name: &str) -> bool {
    let rest = name.strip_prefix("dx.op.").unwrap_or(name).to_ascii_lowercase();
    (rest.starts_with("wave") || rest.starts_with("quad") || rest.contains("deriv") || rest.contains("lod"))
        && !rest.starts_with("wavegetlane")
}

impl Module {
    fn guard_dx_name(&self, f: u32) -> &str {
        self.funcs.get(f as usize).map_or("", |f| f.name.as_str())
    }

    fn import_ty(&mut self, from: &Module, t: Ty) -> Ty {
        let def = match from.types[t.0 as usize].clone() {
            TypeDef::Ptr(p, s) => TypeDef::Ptr(self.import_ty(from, p), s),
            TypeDef::Struct(n, f) => TypeDef::Struct(n, f.into_iter().map(|x| self.import_ty(from, x)).collect()),
            TypeDef::Array(n, e) => TypeDef::Array(n, self.import_ty(from, e)),
            TypeDef::Func(r, p) => {
                let r = self.import_ty(from, r);
                TypeDef::Func(r, p.into_iter().map(|x| self.import_ty(from, x)).collect())
            }
            d => d,
        };
        self.ty(def)
    }

    fn import_const(&mut self, from: &Module, c: u32) -> u32 {
        let (ty, k) = from.consts[c as usize].clone();
        let ty = self.import_ty(from, ty);
        let k = match k {
            Const::Aggregate(p) => Const::Aggregate(p.into_iter().map(|x| self.import_const(from, x)).collect()),
            k => k,
        };
        let V::Const(i) = self.constant(ty, k) else { unreachable!() };
        i
    }

    fn import_func(&mut self, from: &Module, f: u32) -> u32 {
        let src = from.funcs[f as usize].clone();
        if let Some(&i) = self.func_ids.get(&src.name) {
            return i;
        }
        let ty = self.import_ty(from, src.ty);
        let V::Func(i) = self.function(&src.name, ty, src.attr, src.body) else { unreachable!() };
        i
    }

    /// `v` of module `from`, in this module: instructions through `insts`, an instruction it
    /// lacks (a condition of a block nothing reaches) as an undefined flag.
    fn import_value(&mut self, from: &Module, v: V, insts: &HashMap<u32, u32>) -> V {
        match v {
            V::Inst(i) => match insts.get(&i) {
                Some(&j) => V::Inst(j),
                None => {
                    let t = self.int(1);
                    self.undef(t)
                }
            },
            V::Const(c) => V::Const(self.import_const(from, c)),
            V::Func(f) => V::Func(self.import_func(from, f)),
            V::Global(g) => {
                let src: Global = from.globals[g as usize].clone();
                if let Some(i) = self.globals.iter().position(|x| x.name == src.name) {
                    return V::Global(i as u32);
                }
                let (ty, ptr) = (self.import_ty(from, src.ty), self.import_ty(from, src.ptr));
                let init = src.init.map(|c| self.import_const(from, c));
                self.globals.push(Global { name: src.name, ty, ptr, space: src.space, init });
                V::Global(self.globals.len() as u32 - 1)
            }
        }
    }

    /// Whether every operand of `from`'s placed instructions is placed, and every reached
    /// block's condition: a module whose body can be imported whole.
    fn whole(from: &Module) -> bool {
        let placed: std::collections::HashSet<u32> =
            from.blocks.iter().flat_map(|b| b.phis.iter().chain(&b.body).copied()).collect();
        let mut stray = false;
        for &i in &placed {
            super::for_each_operand(&from.insts[i as usize].op, |v| {
                stray |= matches!(v, V::Inst(j) if !placed.contains(&j));
            });
        }
        let reached = from.reached();
        for (b, blk) in from.blocks.iter().enumerate() {
            if let Some(Term::CondBr(V::Inst(j), ..)) = blk.term {
                stray |= reached[b] && !placed.contains(&j);
            }
        }
        !stray
    }

    /// `from`'s blocks and instructions appended to this module; the block its entry is now.
    fn import_body(&mut self, from: &Module) -> usize {
        let base = self.blocks.len();
        for _ in 0..from.blocks.len() {
            self.new_block();
        }
        let mut insts: HashMap<u32, u32> = HashMap::new();
        for blk in &from.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                insts.insert(i, self.insts.len() as u32);
                let ty = self.import_ty(from, from.insts[i as usize].ty);
                self.insts.push(Inst { ty, op: Op::Phi(Vec::new()) });
            }
        }
        for (b, blk) in from.blocks.iter().enumerate() {
            for (&i, phi) in blk.phis.iter().map(|i| (i, true)).chain(blk.body.iter().map(|i| (i, false))) {
                let mut op = from.insts[i as usize].op.clone();
                let mut ops = Vec::new();
                super::for_each_operand(&op, |v| ops.push(v));
                let mut new = ops.into_iter().map(|v| self.import_value(from, v, &insts)).collect::<Vec<_>>().into_iter();
                map_operands(&mut op, |v| *v = new.next().unwrap());
                match &mut op {
                    Op::Phi(inc) => inc.iter_mut().for_each(|x| x.1 += base),
                    Op::Call(f, _) => *f = self.import_func(from, *f),
                    Op::Gep(t, ..) => *t = self.import_ty(from, *t),
                    _ => {}
                }
                let j = insts[&i];
                self.insts[j as usize].op = op;
                if phi { self.blocks[base + b].phis.push(j) } else { self.blocks[base + b].body.push(j) }
            }
            self.blocks[base + b].term = blk.term.map(|t| match t {
                Term::Br(x) => Term::Br(base + x),
                Term::CondBr(c, x, y) => Term::CondBr(self.import_value(from, c, &insts), base + x, base + y),
                Term::Ret => Term::Ret,
            });
        }
        base
    }

    /// `v` of `from` made again at the end of block 0 of this module, with what it is made of:
    /// none when anything in it is not a pure value the entry can make (a phi, memory of the
    /// program's own, a read of other lanes).
    fn remake_in_entry(&mut self, from: &Module, v: V, memo: &mut HashMap<u32, V>) -> Option<V> {
        let V::Inst(i) = v else {
            return Some(self.import_value(from, v, &HashMap::new()));
        };
        if let Some(&x) = memo.get(&i) {
            return Some(x);
        }
        let inst = &from.insts[i as usize];
        let ok = match &inst.op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, _) => {
                let func = &from.funcs[*f as usize];
                let name = func.name.as_str();
                matches!(func.attr, Some(Attr::ReadNone | Attr::ReadOnly))
                    && name.starts_with("dx.op.")
                    && !lane_dependent(name)
                    && !name.contains("sample")
                    && !name.contains("Gather")
            }
            _ => false,
        };
        if !ok {
            return None;
        }
        let mut op = inst.op.clone();
        let mut ops = Vec::new();
        super::for_each_operand(&op, |x| ops.push(x));
        let mut new = Vec::with_capacity(ops.len());
        for x in ops {
            new.push(self.remake_in_entry(from, x, memo)?);
        }
        let mut new = new.into_iter();
        map_operands(&mut op, |x| *x = new.next().unwrap());
        if let Op::Call(f, _) = &mut op {
            *f = self.import_func(from, *f);
        }
        let ty = self.import_ty(from, inst.ty);
        let x = self.push(0, ty, op);
        memo.insert(i, x);
        Some(x)
    }

    /// Every use of the instructions `repl` names, given its value instead.
    fn replace_uses(&mut self, repl: &HashMap<u32, V>) {
        let to = |v: &mut V| {
            if let V::Inst(i) = *v
                && let Some(&r) = repl.get(&i)
            {
                *v = r;
            }
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, to);
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, ..)) = &mut blk.term {
                to(c);
            }
        }
    }

    fn reached_insts(&self, from: usize) -> u32 {
        let mut seen = vec![false; self.blocks.len()];
        let mut stack = vec![from];
        seen[from] = true;
        let mut n = 0;
        while let Some(b) = stack.pop() {
            n += (self.blocks[b].phis.len() + self.blocks[b].body.len()) as u32;
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        n
    }

    /// This finished program (the plain translation) with a copy per key of `keys` behind
    /// entry tests ([`crate::emit::spec::with_guards`]). `pre` is the program before its
    /// clean-up and `reads` the reads of table constant dwords the lowering made in it. Gives
    /// what was made; the module is changed only when it says `applied`.
    pub(crate) fn join_guards(&mut self, pre: &Module, reads: &[Read], keys: &[Vec<Guard>], passes: u32) -> Option<GuardPaths> {
        let plain = self.spec_stats().insts;
        // The copies: `pre` with the key's dwords as literals, cleaned up.
        let mut copies: Vec<(usize, Module, BTreeSet<((u8, u32), u32, u32)>)> = Vec::new();
        for (k, key) in keys.iter().enumerate() {
            let want: HashMap<((u8, u32), u32), u32> = key.iter().map(|&(s, d, b, v)| (((s, d), b), v)).collect();
            let mut copy = pre.clone();
            let mut repl = HashMap::new();
            let mut taken = BTreeSet::new();
            for &(place, byte, x, _) in reads {
                let (Some(&v), V::Inst(i)) = (want.get(&(place, byte)), x) else { continue };
                let ty = copy.insts[i as usize].ty;
                let lit = match copy.types[ty.0 as usize] {
                    TypeDef::Float => copy.f32(v),
                    TypeDef::Int(32) => copy.int_const(ty, i64::from(v as i32)),
                    _ => continue,
                };
                repl.insert(i, lit);
                taken.insert((place, byte, v));
            }
            if taken.is_empty() {
                continue;
            }
            copy.replace_uses(&repl);
            copy.optimise(passes);
            if !Self::whole(&copy) {
                continue;
            }
            let n = copy.spec_stats().insts;
            // The test of the key alone: a load, an extract, a compare and an and per dword.
            if !worth_guarding(4 * taken.len() as u32, n, plain) {
                continue;
            }
            copies.push((k, copy, taken));
        }
        let mut paths = GuardPaths { fallback: plain, taken: vec![None; keys.len()], ..GuardPaths::default() };
        if copies.is_empty() || !Self::whole(self) {
            return Some(paths);
        }
        // One read per place to make the test's loads from: its row load and its row.
        let mut recipe: HashMap<(u8, u32), (V, u32)> = HashMap::new();
        for &(place, byte, _, row) in reads {
            recipe.entry(place).or_insert((row, byte >> 4));
        }
        let mut joined = self.clone();
        // The plain body's entry moves to a new block: block 0 is the tests'.
        let rest = joined.new_block();
        joined.blocks[rest].body = std::mem::take(&mut joined.blocks[0].body);
        joined.blocks[rest].phis = std::mem::take(&mut joined.blocks[0].phis);
        joined.blocks[rest].term = joined.blocks[0].term.take();
        for b in 0..joined.blocks.len() {
            for p in joined.blocks[b].phis.clone() {
                if let Op::Phi(inc) = &mut joined.insts[p as usize].op {
                    for x in inc.iter_mut() {
                        if x.1 == 0 {
                            x.1 = rest;
                        }
                    }
                }
            }
        }
        // The tests' loads, each row once.
        let mut memo = HashMap::new();
        let mut rows: HashMap<((u8, u32), u32), V> = HashMap::new();
        let mut test_loads: Vec<(u32, Vec<((u8, u32), u32)>)> = Vec::new();
        let i32t = joined.int(32);
        let mut oks: Vec<(usize, V)> = Vec::new();
        for (k, _, taken) in &copies {
            let mut ok: Option<V> = None;
            for &(place, byte, v) in taken {
                let &(r, rrow) = recipe.get(&place)?;
                let row = match rows.get(&(place, byte >> 4)) {
                    Some(&x) => x,
                    None => {
                        let V::Inst(ri) = r else { return Some(paths) };
                        let Op::Call(f, args) = pre.insts[ri as usize].op.clone() else { return Some(paths) };
                        if !pre.guard_dx_name(f).starts_with("dx.op.rawBufferLoad") || args.len() != 6 {
                            return Some(paths);
                        }
                        let mut new = Vec::new();
                        for &a in &args {
                            new.push(joined.remake_in_entry(pre, a, &mut memo)?);
                        }
                        let delta = ((byte >> 4) as i64 - rrow as i64) * 16;
                        if delta != 0 {
                            let d = joined.i32(delta as u32);
                            new[2] = joined.bin(0, Bin::Add, new[2], d);
                        }
                        let f = joined.import_func(pre, f);
                        let ty = joined.import_ty(pre, pre.insts[ri as usize].ty);
                        let x = joined.push(0, ty, Op::Call(f, new));
                        let V::Inst(xi) = x else { unreachable!() };
                        test_loads.push((xi, Vec::new()));
                        rows.insert((place, byte >> 4), x);
                        x
                    }
                };
                if let Some(t) = test_loads.iter_mut().find(|t| V::Inst(t.0) == row) {
                    t.1.push((place, byte));
                }
                let x = joined.extract(0, row, (byte >> 2) & 3);
                let x = if joined.types[joined.type_of(x).0 as usize] == TypeDef::Float {
                    joined.cast(0, Cast::Bitcast, x, i32t)
                } else {
                    x
                };
                let lit = joined.i32(v);
                let eq = joined.cmp(0, pred::EQ, x, lit);
                ok = Some(match ok {
                    None => eq,
                    Some(o) => joined.bin(0, Bin::And, o, eq),
                });
            }
            oks.push((*k, ok?));
        }
        // The copies, then the chain of tests: each key's copy when its dwords hold, else the
        // next test, the plain body last.
        let mut entries = Vec::new();
        for (_, copy, _) in &copies {
            entries.push(joined.import_body(copy));
        }
        let mut at = 0;
        for (j, &(_, ok)) in oks.iter().enumerate() {
            let next = if j + 1 == oks.len() { rest } else { joined.new_block() };
            joined.blocks[at].term = Some(Term::CondBr(ok, entries[j], next));
            at = next;
        }
        entries.push(rest);
        let test = (joined.blocks[0].phis.len() + joined.blocks[0].body.len()) as u32;
        for (j, (k, _, _)) in copies.iter().enumerate() {
            paths.taken[*k] = Some(joined.reached_insts(entries[j]));
        }
        paths.test = test;
        paths.fallback = joined.reached_insts(rest);
        paths.entries = entries;
        paths.test_loads = test_loads;
        paths.applied = paths.taken.iter().flatten().all(|&n| worth_guarding(test, n, plain));
        if paths.applied {
            *self = joined;
        }
        Some(paths)
    }
}
