//! A value variant guarded on the card (`emit::spec::with_guard`): the finished program keeps
//! its body as it is and gains a copy of it in which some table constant dwords are literals,
//! cleaned up on its own, behind a test at entry of those dwords as the card reads them. Each
//! body ends the program, so whichever runs does exactly what it would alone; the test reads
//! constant buffers only, so its branch is uniform over the wave. Nothing is cleaned up across
//! the two bodies, so the plain one is the plain translation instruction for instruction and no
//! value lives from the test into either.

use std::collections::{BTreeSet, HashMap};

use super::{Bin, Cast, Const, Global, Module, Op, Term, Ty, TypeDef, V, map_operands, pred, successors};
use crate::emit::shader::SLOT_TABLE_CBVS;
use crate::emit::spec::GuardPaths;

impl Module {
    /// The root CBV place and row of a `cbufferLoadLegacy` of a table constant view.
    fn table_row(&self, i: u32) -> Option<(u32, u32)> {
        let Op::Call(_, args) = &self.insts[i as usize].op else { return None };
        if !self.dx_name(&self.insts[i as usize].op)?.starts_with("dx.op.cbufferLoadLegacy") {
            return None;
        }
        let (slot, class) = self.root_binding(*args.get(1)?)?;
        let k = slot.checked_sub(i64::from(SLOT_TABLE_CBVS)).filter(|_| class == 2)?;
        Some((u32::try_from(k).ok()?, u32::try_from(self.int_value(*args.get(2)?)?).ok()?))
    }

    /// The reads of `guard`'s (place, byte) dwords in reached code: extracts of table rows.
    fn guarded_reads(&self, guard: &HashMap<(u32, u32), u32>) -> Vec<(u32, (u32, u32), u32)> {
        let reached = self.reached();
        let mut out = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                let Op::Extract(V::Inst(l), c) = self.insts[i as usize].op else { continue };
                let Some((k, row)) = self.table_row(l) else { continue };
                let at = (k, row * 16 + 4 * c);
                if let Some(&v) = guard.get(&at) {
                    out.push((i, at, v));
                }
            }
        }
        out
    }

    /// Makes `guard`'s dwords literals where the program reads them; gives the ones it made (the
    /// dwords a copy taking these values depends on). Integers and floats of 32 bits only.
    pub(crate) fn take_literals(&mut self, guard: &[(u32, u32, u32)]) -> BTreeSet<(u32, u32, u32)> {
        let want: HashMap<(u32, u32), u32> = guard.iter().map(|&(k, b, v)| ((k, b), v)).collect();
        let mut repl: HashMap<u32, V> = HashMap::new();
        let mut taken = BTreeSet::new();
        for (i, (k, b), v) in self.guarded_reads(&want) {
            let ty = self.insts[i as usize].ty;
            let lit = match self.types[ty.0 as usize] {
                TypeDef::Float => self.f32(v),
                TypeDef::Int(32) => self.int_const(ty, i64::from(v as i32)),
                _ => continue,
            };
            repl.insert(i, lit);
            taken.insert((k, b, v));
        }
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
        taken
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

    fn import_value(&mut self, from: &Module, v: V, insts: &HashMap<u32, u32>) -> V {
        match v {
            // A condition of a block nothing reaches, left naming a dropped instruction.
            V::Inst(i) => match insts.get(&i) {
                Some(&j) => V::Inst(j),
                None => {
                    let t = self.int(1);
                    self.undef(t)
                }
            },
            V::Const(c) => V::Const(self.import_const(from, c)),
            V::Func(f) => {
                let src = from.funcs[f as usize].clone();
                if let Some(&i) = self.func_ids.get(&src.name) {
                    return V::Func(i);
                }
                let ty = self.import_ty(from, src.ty);
                self.function(&src.name, ty, src.attr, src.body)
            }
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

    /// Joins `copy` (this program with `taken`'s dwords as literals, cleaned up) to this finished
    /// program behind a test at entry of those dwords: the copy runs when the card's bytes hold
    /// the literals, this body otherwise. False, changing nothing, when this program has no read
    /// of a taken dword to test through.
    pub(crate) fn join_guarded(&mut self, copy: &Module, taken: &BTreeSet<(u32, u32, u32)>) -> bool {
        // A load of each taken dword's view, for its handle chain, function and row type.
        let mut by_place: HashMap<u32, u32> = HashMap::new();
        for blk in &self.blocks {
            for &i in &blk.body {
                if let Some((k, _)) = self.table_row(i) {
                    by_place.entry(k).or_insert(i);
                }
            }
        }
        if taken.is_empty() || taken.iter().any(|(k, ..)| !by_place.contains_key(k)) {
            return false;
        }
        let placed: std::collections::HashSet<u32> =
            copy.blocks.iter().flat_map(|b| b.phis.iter().chain(&b.body).copied()).collect();
        let mut stray = false;
        for &i in &placed {
            super::for_each_operand(&copy.insts[i as usize].op, |v| stray |= matches!(v, V::Inst(j) if !placed.contains(&j)));
        }
        let reached = copy.reached();
        for (b, blk) in copy.blocks.iter().enumerate() {
            if let Some(Term::CondBr(V::Inst(j), ..)) = blk.term
                && !placed.contains(&j)
            {
                stray |= reached[b];
            }
        }
        if stray {
            return false;
        }
        // This body's entry moves to a new block (block 0 becomes the test).
        let rest = self.new_block();
        self.blocks[rest].body = std::mem::take(&mut self.blocks[0].body);
        self.blocks[rest].phis = std::mem::take(&mut self.blocks[0].phis);
        self.blocks[rest].term = self.blocks[0].term.take();
        let n0 = self.blocks.len();
        for b in 0..n0 {
            for p in self.blocks[b].phis.clone() {
                if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                    for x in inc.iter_mut() {
                        if x.1 == 0 {
                            x.1 = rest;
                        }
                    }
                }
            }
        }
        // The copy's blocks and instructions, renumbered into this module.
        let base = self.blocks.len();
        for _ in 0..copy.blocks.len() {
            self.new_block();
        }
        let mut insts: HashMap<u32, u32> = HashMap::new();
        for blk in &copy.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                insts.insert(i, self.insts.len() as u32);
                let ty = self.import_ty(copy, copy.insts[i as usize].ty);
                self.insts.push(super::Inst { ty, op: Op::Phi(Vec::new()) });
            }
        }
        for (b, blk) in copy.blocks.iter().enumerate() {
            for (&i, phi) in blk.phis.iter().map(|i| (i, true)).chain(blk.body.iter().map(|i| (i, false))) {
                let mut op = copy.insts[i as usize].op.clone();
                let mut ops = Vec::new();
                super::for_each_operand(&op, |v| ops.push(v));
                let mut new = ops.into_iter().map(|v| self.import_value(copy, v, &insts)).collect::<Vec<_>>().into_iter();
                map_operands(&mut op, |v| *v = new.next().unwrap());
                match &mut op {
                    Op::Phi(inc) => inc.iter_mut().for_each(|x| x.1 += base),
                    Op::Call(f, _) => {
                        let V::Func(g) = self.import_value(copy, V::Func(*f), &insts) else { unreachable!() };
                        *f = g;
                    }
                    Op::Gep(t, ..) => *t = self.import_ty(copy, *t),
                    _ => {}
                }
                let j = insts[&i];
                self.insts[j as usize].op = op;
                if phi { self.blocks[base + b].phis.push(j) } else { self.blocks[base + b].body.push(j) }
            }
            self.blocks[base + b].term = blk.term.map(|t| match t {
                Term::Br(x) => Term::Br(base + x),
                Term::CondBr(c, x, y) => Term::CondBr(self.import_value(copy, c, &insts), base + x, base + y),
                Term::Ret => Term::Ret,
            });
        }
        // The test: each taken dword read as the plain program reads it, compared bitwise.
        let mut handles: HashMap<u32, V> = HashMap::new();
        let mut rows: HashMap<(u32, u32), V> = HashMap::new();
        let mut ok: Option<V> = None;
        let i32t = self.int(32);
        for &(k, byte, v) in taken {
            let l = by_place[&k];
            let Op::Call(f, args) = self.insts[l as usize].op.clone() else { unreachable!() };
            let ret = self.insts[l as usize].ty;
            let h = match handles.get(&k) {
                Some(&h) => h,
                None => {
                    let h = self.remake(args[1]);
                    handles.insert(k, h);
                    h
                }
            };
            let row = match rows.get(&(k, byte >> 4)) {
                Some(&r) => r,
                None => {
                    let ri = self.i32(byte >> 4);
                    let r = self.push(0, ret, Op::Call(f, vec![args[0], h, ri]));
                    rows.insert((k, byte >> 4), r);
                    r
                }
            };
            let x = self.extract(0, row, (byte >> 2) & 3);
            let x = if self.is_float_ty(self.type_of(x)) { self.cast(0, Cast::Bitcast, x, i32t) } else { x };
            let lit = self.i32(v);
            let eq = self.cmp(0, pred::EQ, x, lit);
            ok = Some(match ok {
                None => eq,
                Some(o) => self.bin(0, Bin::And, o, eq),
            });
        }
        self.blocks[0].term = Some(Term::CondBr(ok.unwrap(), base, rest));
        true
    }

    /// A handle made again in the entry: the chain of handle calls of constant arguments `h` is.
    fn remake(&mut self, h: V) -> V {
        let V::Inst(i) = h else { return h };
        let Op::Call(f, args) = self.insts[i as usize].op.clone() else { return h };
        let args = args.into_iter().map(|a| if matches!(a, V::Inst(_)) { self.remake(a) } else { a }).collect();
        let ty = self.insts[i as usize].ty;
        self.push(0, ty, Op::Call(f, args))
    }

    /// The instructions of the entry test and of each side of it, of a module
    /// [`Self::join_guarded`] made (the test's true side is the copy).
    pub(crate) fn guard_paths(&self) -> GuardPaths {
        let Some(Term::CondBr(_, t, f)) = self.blocks.first().and_then(|b| b.term) else {
            return GuardPaths::default();
        };
        let side = |from: usize| -> u32 {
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
        };
        GuardPaths {
            test: (self.blocks[0].phis.len() + self.blocks[0].body.len()) as u32,
            taken: side(t),
            fallback: side(f),
            taken_peak: 0,
            applied: false,
        }
    }
}
