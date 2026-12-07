//! [`FOLD`](super::FOLD): monotone guarded-demand simplification of `select`
//! chains and `and` guards (`Module::simplify_guarded_uses`).
//!
//! A value's demand is two small sets of `i1` values: those known `true` and
//! those known `false` in every lane where the value is read. Using a monotone
//! lattice instead of a single-polar domain preserves facts when a `select`
//! is reached both as the false arm of another `select` and unguarded.
//!
//! Transfer, from a demand `d = (T, F)`:
//! - `select(c, t, f)`: `c` gets `d`; `t` gets `(T + conj(c), F)`; `f` gets
//!   `(T, F + disj(c))`, where `conj` splits an `and` tree into its leaves and
//!   `disj` an `or` tree. When `d` already says which way `c` goes, only that
//!   arm is read, with `d`, and `c` gets nothing known.
//! - `and(a, b)` (`i1`): `a` gets `d`, `b` gets `(T + conj(a), F)` (operands
//!   in id order).
//! - a phi: the facts whose definition dominates the phi's block, on every
//!   incoming value.
//! - a pure per-lane operation that cannot trap: `d` on every operand; any
//!   other: nothing.
//!
//! Every transfer only adds facts to what `d` holds, so the fixed point is
//! exact and independent of work-list order.

use super::super::{Bin, Func, Module, Op, Term, TypeDef, V, for_each_operand};
use super::{Effect, dominates, map_operands};

const MAX_SET_BASE: usize = 8;
const MAX_SET: usize = 16;

/// Small sorted set of `i1` instruction ids; an insert into a full set is
/// dropped (fewer facts: still exact).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Set {
    items: [u32; MAX_SET],
    len: u8,
}

impl Set {
    const EMPTY: Self = Self {
        items: [0; MAX_SET],
        len: 0,
    };

    fn as_slice(&self) -> &[u32] {
        &self.items[..self.len as usize]
    }

    fn contains(&self, id: u32) -> bool {
        self.as_slice().binary_search(&id).is_ok()
    }

    fn insert_cap(&mut self, id: u32, cap: usize) {
        if let Err(pos) = self.as_slice().binary_search(&id)
            && (self.len as usize) < cap
        {
            let len = self.len as usize;
            self.items.copy_within(pos..len, pos + 1);
            self.items[pos] = id;
            self.len += 1;
        }
    }

    /// The leaves of `v`'s tree of `bin` (`and` or `or`), at most 8 deep.
    fn leaves(insts: &[super::super::Inst], v: V, bin: Bin, cap: usize) -> Self {
        let mut out = Self::EMPTY;
        let mut stack = [(v, 8u8); 16];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let (cur, depth) = stack[sp];
            let V::Inst(id) = cur else { continue };
            match insts[id as usize].op {
                Op::Bin(b, x, y) if b == bin && depth > 0 && sp + 2 <= stack.len() => {
                    stack[sp] = (y, depth - 1);
                    stack[sp + 1] = (x, depth - 1);
                    sp += 2;
                }
                _ => out.insert_cap(id, cap),
            }
        }
        out
    }

    fn intersect(self, other: Self) -> Self {
        let mut out = Self::EMPTY;
        for &id in self.as_slice() {
            if other.contains(id) {
                out.items[out.len as usize] = id;
                out.len += 1;
            }
        }
        out
    }

    fn union_cap(mut self, other: Self, cap: usize) -> Self {
        for &id in other.as_slice() {
            self.insert_cap(id, cap);
        }
        self
    }

    fn filter_dom(self, def_block: &[usize], idom: &[usize], b: usize) -> Self {
        let mut out = Self::EMPTY;
        for &id in self.as_slice() {
            let gb = def_block[id as usize];
            if gb != usize::MAX && gb != b && dominates(idom, gb, b) {
                out.items[out.len as usize] = id;
                out.len += 1;
            }
        }
        out
    }
}

/// What is known where a value is read: `None` = not read at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Facts {
    t: Set,
    f: Set,
}

impl Facts {
    const NONE: Self = Self {
        t: Set::EMPTY,
        f: Set::EMPTY,
    };

    fn known(&self) -> bool {
        self.t.len > 0 || self.f.len > 0
    }
}

fn join(a: Option<Facts>, b: Facts) -> Facts {
    match a {
        None => b,
        Some(a) => Facts {
            t: a.t.intersect(b.t),
            f: a.f.intersect(b.f),
        },
    }
}

type Insts = [super::super::Inst];

fn bool_const(m: &Module, v: V) -> Option<bool> {
    match v {
        V::Const(c) => match m.consts.get(c as usize) {
            Some((t, super::super::Const::Int(k)))
                if matches!(m.types[t.0 as usize], TypeDef::Int(1)) =>
            {
                Some((*k & 1) != 0)
            }
            _ => None,
        },
        _ => None,
    }
}

fn implied_true(m: &Module, v: V, d: &Facts, depth: u8, deep: bool) -> bool {
    let V::Inst(id) = v else { return false };
    if d.t.contains(id) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let inst = &m.insts[id as usize];
    match inst.op {
        Op::Bin(Bin::And, a, b) => {
            implied_true(m, a, d, depth - 1, deep) && implied_true(m, b, d, depth - 1, deep)
        }
        Op::Bin(Bin::Or, a, b) => {
            implied_true(m, a, d, depth - 1, deep) || implied_true(m, b, d, depth - 1, deep)
        }
        Op::Bin(Bin::Xor, a, b)
            if deep && matches!(m.types[inst.ty.0 as usize], TypeDef::Int(1)) =>
        {
            (bool_const(m, b) == Some(true) && implied_false(m, a, d, depth - 1, deep))
                || (bool_const(m, a) == Some(true) && implied_false(m, b, d, depth - 1, deep))
        }
        Op::Select(p, t, f) if deep && matches!(m.types[inst.ty.0 as usize], TypeDef::Int(1)) => {
            match (bool_const(m, t), bool_const(m, f)) {
                (Some(false), _) => {
                    implied_false(m, p, d, depth - 1, deep)
                        && implied_true(m, f, d, depth - 1, deep)
                }
                (_, Some(false)) => {
                    implied_true(m, p, d, depth - 1, deep)
                        && implied_true(m, t, d, depth - 1, deep)
                }
                (Some(true), _) => {
                    implied_true(m, p, d, depth - 1, deep)
                        || implied_true(m, f, d, depth - 1, deep)
                }
                (_, Some(true)) => {
                    implied_false(m, p, d, depth - 1, deep)
                        || implied_true(m, t, d, depth - 1, deep)
                }
                _ => false,
            }
        }
        _ => false,
    }
}

/// `v` is false: one of its `and` leaves is a known-false value, all of its
/// `or` leaves are, or it is `xor(x, true)` with `x` known true (plus
/// constant-arm `i1` `select` when `deep` is set).
fn implied_false(m: &Module, v: V, d: &Facts, depth: u8, deep: bool) -> bool {
    let V::Inst(id) = v else { return false };
    if d.f.contains(id) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let inst = &m.insts[id as usize];
    match inst.op {
        Op::Bin(Bin::And, a, b) => {
            implied_false(m, a, d, depth - 1, deep) || implied_false(m, b, d, depth - 1, deep)
        }
        Op::Bin(Bin::Or, a, b) => {
            implied_false(m, a, d, depth - 1, deep) && implied_false(m, b, d, depth - 1, deep)
        }
        Op::Bin(Bin::Xor, a, b) if matches!(m.types[inst.ty.0 as usize], TypeDef::Int(1)) => {
            (bool_const(m, b) == Some(true) && implied_true(m, a, d, depth - 1, deep))
                || (bool_const(m, a) == Some(true) && implied_true(m, b, d, depth - 1, deep))
        }
        Op::Select(p, t, f) if deep && matches!(m.types[inst.ty.0 as usize], TypeDef::Int(1)) => {
            match (bool_const(m, t), bool_const(m, f)) {
                (Some(false), _) => {
                    implied_true(m, p, d, depth - 1, deep)
                        || implied_false(m, f, d, depth - 1, deep)
                }
                (_, Some(false)) => {
                    implied_false(m, p, d, depth - 1, deep)
                        || implied_false(m, t, d, depth - 1, deep)
                }
                (Some(true), _) => {
                    implied_false(m, p, d, depth - 1, deep)
                        && implied_false(m, f, d, depth - 1, deep)
                }
                (_, Some(true)) => {
                    implied_true(m, p, d, depth - 1, deep)
                        && implied_false(m, t, d, depth - 1, deep)
                }
                _ => false,
            }
        }
        _ => false,
    }
}

fn implied_cond(m: &Module, c: V, d: &Facts, deep: bool) -> Option<bool> {
    if !d.known() {
        return None;
    }
    if implied_true(m, c, d, 8, deep) {
        Some(true)
    } else if implied_false(m, c, d, 8, deep) {
        Some(false)
    } else {
        None
    }
}

/// `c` itself first (a set that is full keeps it), then its leaves.
fn atoms(insts: &Insts, c: V, bin: Bin, cap: usize) -> Set {
    let mut s = Set::EMPTY;
    if let V::Inst(id) = c {
        s.insert_cap(id, cap);
    }
    s.union_cap(Set::leaves(insts, c, bin, cap), cap)
}

fn assert_fact(m: &Module, d: &mut Facts, c: V, val: bool, depth: u8, cap: usize) {
    let V::Inst(id) = c else { return };
    if val {
        d.t.insert_cap(id, cap);
    } else {
        d.f.insert_cap(id, cap);
    }
    if depth == 0 {
        return;
    }
    let inst = &m.insts[id as usize];
    match inst.op {
        Op::Bin(Bin::And, a, b) if val => {
            assert_fact(m, d, a, true, depth - 1, cap);
            assert_fact(m, d, b, true, depth - 1, cap);
        }
        Op::Bin(Bin::Or, a, b) if !val => {
            assert_fact(m, d, a, false, depth - 1, cap);
            assert_fact(m, d, b, false, depth - 1, cap);
        }
        Op::Bin(Bin::Xor, a, b) if matches!(m.types[inst.ty.0 as usize], TypeDef::Int(1)) => {
            if bool_const(m, b) == Some(true) {
                assert_fact(m, d, a, !val, depth - 1, cap);
            } else if bool_const(m, a) == Some(true) {
                assert_fact(m, d, b, !val, depth - 1, cap);
            }
        }
        Op::Select(p, t, f) if matches!(m.types[inst.ty.0 as usize], TypeDef::Int(1)) => {
            match (val, bool_const(m, t), bool_const(m, f)) {
                (true, Some(false), _) => {
                    assert_fact(m, d, p, false, depth - 1, cap);
                    assert_fact(m, d, f, true, depth - 1, cap);
                }
                (true, _, Some(false)) => {
                    assert_fact(m, d, p, true, depth - 1, cap);
                    assert_fact(m, d, t, true, depth - 1, cap);
                }
                (false, Some(true), _) => {
                    assert_fact(m, d, p, false, depth - 1, cap);
                    assert_fact(m, d, f, false, depth - 1, cap);
                }
                (false, _, Some(true)) => {
                    assert_fact(m, d, p, true, depth - 1, cap);
                    assert_fact(m, d, t, false, depth - 1, cap);
                }
                _ => {}
            }
        }
        _ => {}
    }
}

fn arm_true(m: &Module, d: Facts, c: V, deep: bool) -> Facts {
    if !deep {
        return Facts {
            t: d.t.union_cap(atoms(&m.insts, c, Bin::And, MAX_SET_BASE), MAX_SET_BASE),
            f: d.f,
        };
    }
    let mut out = d;
    assert_fact(m, &mut out, c, true, 8, MAX_SET);
    out
}

fn arm_false(m: &Module, d: Facts, c: V, deep: bool) -> Facts {
    if !deep {
        return Facts {
            t: d.t,
            f: d.f.union_cap(atoms(&m.insts, c, Bin::Or, MAX_SET_BASE), MAX_SET_BASE),
        };
    }
    let mut out = d;
    assert_fact(m, &mut out, c, false, 8, MAX_SET);
    out
}

fn is_i1_and(m: &Module, i: u32) -> Option<(V, V)> {
    match m.insts[i as usize].op {
        Op::Bin(Bin::And, a, b)
            if matches!(m.types[m.insts[i as usize].ty.0 as usize], TypeDef::Int(1)) =>
        {
            Some((a, b))
        }
        _ => None,
    }
}

fn is_i1_or(m: &Module, i: u32) -> Option<(V, V)> {
    match m.insts[i as usize].op {
        Op::Bin(Bin::Or, a, b)
            if matches!(m.types[m.insts[i as usize].ty.0 as usize], TypeDef::Int(1)) =>
        {
            Some((a, b))
        }
        _ => None,
    }
}

fn can_propagate(m: &Module, funcs: &[Func], effects: &[Effect], i: u32) -> bool {
    let inst = &m.insts[i as usize];
    match &inst.op {
        Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, _, _)
            if matches!(m.types[inst.ty.0 as usize], TypeDef::Int(_)) =>
        {
            false
        }
        Op::Bin(..) | Op::Cmp(..) | Op::Cast(..) | Op::Extract(..) | Op::Select(..) => true,
        Op::Call(f, _) => {
            if effects[*f as usize] != Effect::Pure {
                return false;
            }
            let name = funcs[*f as usize].name.as_str();
            let name = name.strip_prefix("dx.op.").unwrap_or(name);
            Module::is_speculatable_pure_call(name)
        }
        _ => false,
    }
}

impl Module {
    /// Monotone guarded-demand simplification over `select` chains and `and` guards.
    pub(super) fn simplify_guarded_uses(&mut self, deep: bool) -> bool {
        if self.blocks.is_empty() || self.insts.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let effects = self.effects();
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }

        let mut demand: Vec<Option<Facts>> = vec![None; self.insts.len()];
        let mut in_work = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let push = |demand: &mut [Option<Facts>],
                    in_work: &mut [bool],
                    work: &mut Vec<u32>,
                    v: V,
                    d: Facts| {
            if let V::Inst(idx) = v {
                let u = idx as usize;
                if def_block[u] != usize::MAX {
                    let merged = join(demand[u], d);
                    if Some(merged) != demand[u] {
                        demand[u] = Some(merged);
                        if !in_work[u] {
                            in_work[u] = true;
                            work.push(idx);
                        }
                    }
                }
            }
        };

        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                if self.has_effect(&effects, i) {
                    push(&mut demand, &mut in_work, &mut work, V::Inst(i), Facts::NONE);
                }
            }
            if let Some(Term::CondBr(c, ..)) = self.blocks[b].term {
                push(&mut demand, &mut in_work, &mut work, c, Facts::NONE);
            }
        }

        let phi_edge_facts = |m: &Module, base: Facts, pb: usize, pred: usize| -> Facts {
            if !deep {
                return base;
            }
            if let Some(Term::CondBr(c, t, f)) = m.blocks[pred].term
                && t != f
            {
                if t == pb {
                    return arm_true(m, base, c, true);
                }
                if f == pb {
                    return arm_false(m, base, c, true);
                }
            }
            base
        };

        while let Some(i) = work.pop() {
            in_work[i as usize] = false;
            let Some(d) = demand[i as usize] else { continue };
            if let Some((a, b)) = is_i1_and(self, i) {
                let (first, second) = if a <= b { (a, b) } else { (b, a) };
                push(&mut demand, &mut in_work, &mut work, first, d);
                let sd = arm_true(self, d, first, deep);
                push(&mut demand, &mut in_work, &mut work, second, sd);
                continue;
            }
            if deep && let Some((a, b)) = is_i1_or(self, i) {
                let (first, second) = if a <= b { (a, b) } else { (b, a) };
                push(&mut demand, &mut in_work, &mut work, first, d);
                let sd = arm_false(self, d, first, true);
                push(&mut demand, &mut in_work, &mut work, second, sd);
                continue;
            }
            match &self.insts[i as usize].op {
                &Op::Select(c, t, f) => {
                    if let Some(want) = implied_cond(self, c, &d, deep) {
                        push(&mut demand, &mut in_work, &mut work, c, Facts::NONE);
                        push(&mut demand, &mut in_work, &mut work, if want { t } else { f }, d);
                    } else {
                        push(&mut demand, &mut in_work, &mut work, c, d);
                        let td = arm_true(self, d, c, deep);
                        let fd = arm_false(self, d, c, deep);
                        push(&mut demand, &mut in_work, &mut work, t, td);
                        push(&mut demand, &mut in_work, &mut work, f, fd);
                    }
                }
                Op::Phi(inc) => {
                    let pb = def_block[i as usize];
                    let prop = Facts {
                        t: d.t.filter_dom(&def_block, &tree.idom, pb),
                        f: d.f.filter_dom(&def_block, &tree.idom, pb),
                    };
                    for &(v, pred) in inc {
                        let edge_d = phi_edge_facts(self, prop, pb, pred);
                        push(&mut demand, &mut in_work, &mut work, v, edge_d);
                    }
                }
                op => {
                    let prop = if can_propagate(self, &self.funcs, &effects, i) {
                        d
                    } else {
                        Facts::NONE
                    };
                    for_each_operand(op, |v| {
                        push(&mut demand, &mut in_work, &mut work, v, prop);
                    });
                }
            }
        }

        let (true_k, false_k) = (self.bool(true), self.bool(false));
        let subst = |m: &Module, mut v: V, d: &Facts| -> V {
            if !d.known() {
                return v;
            }
            while let V::Inst(s) = v
                && let Op::Select(c, t, f) = m.insts[s as usize].op
                && let Some(want) = implied_cond(m, c, d, deep)
            {
                v = if want { t } else { f };
            }
            match implied_cond(m, v, d, deep) {
                Some(true) => true_k,
                Some(false) => false_k,
                None => v,
            }
        };
        let mut changed = false;

        // Phis first, then bodies in reverse dominator order and reverse
        // instruction order: every consumer reads a select's operands before
        // that select is rewritten.
        for &b in &tree.order {
            for n in 0..self.blocks[b].phis.len() {
                let p = self.blocks[b].phis[n];
                let Some(d) = demand[p as usize] else { continue };
                let pd = Facts {
                    t: d.t.filter_dom(&def_block, &tree.idom, b),
                    f: d.f.filter_dom(&def_block, &tree.idom, b),
                };
                if !deep && !pd.known() {
                    continue;
                }
                let Op::Phi(ref inc) = self.insts[p as usize].op else {
                    continue;
                };
                let mut updated: Option<Vec<(V, usize)>> = None;
                for (idx, &(v, pred)) in inc.iter().enumerate() {
                    let edge_d = phi_edge_facts(self, pd, b, pred);
                    if !edge_d.known() {
                        continue;
                    }
                    let nv = subst(self, v, &edge_d);
                    if nv != v {
                        updated.get_or_insert_with(|| inc.clone())[idx].0 = nv;
                    }
                }
                if let Some(buf) = updated {
                    self.insts[p as usize].op = Op::Phi(buf);
                    changed = true;
                }
            }
        }

        for &b in tree.order.iter().rev() {
            for n in (0..self.blocks[b].body.len()).rev() {
                let i = self.blocks[b].body[n];
                let Some(d) = demand[i as usize] else { continue };
                if let Some((a, b2)) = is_i1_and(self, i) {
                    let (a_first, first, second) =
                        if a <= b2 { (true, a, b2) } else { (false, b2, a) };
                    let sd = arm_true(self, d, first, deep);
                    let nfirst = subst(self, first, &d);
                    let nsecond = subst(self, second, &sd);
                    let (na, nb) = if a_first {
                        (nfirst, nsecond)
                    } else {
                        (nsecond, nfirst)
                    };
                    if (na, nb) != (a, b2) {
                        self.insts[i as usize].op = Op::Bin(Bin::And, na, nb);
                        changed = true;
                    }
                    continue;
                }
                if deep && let Some((a, b2)) = is_i1_or(self, i) {
                    let (a_first, first, second) =
                        if a <= b2 { (true, a, b2) } else { (false, b2, a) };
                    let sd = arm_false(self, d, first, true);
                    let nfirst = subst(self, first, &d);
                    let nsecond = subst(self, second, &sd);
                    let (na, nb) = if a_first {
                        (nfirst, nsecond)
                    } else {
                        (nsecond, nfirst)
                    };
                    if (na, nb) != (a, b2) {
                        self.insts[i as usize].op = Op::Bin(Bin::Or, na, nb);
                        changed = true;
                    }
                    continue;
                }
                match self.insts[i as usize].op {
                    Op::Select(c, t, f) => {
                        if implied_cond(self, c, &d, deep).is_some() {
                            // Every live consumer unwraps `i` directly.
                            continue;
                        }
                        let td = arm_true(self, d, c, deep);
                        let fd = arm_false(self, d, c, deep);
                        let nc = subst(self, c, &d);
                        let nt = subst(self, t, &td);
                        let nf = subst(self, f, &fd);
                        if (nc, nt, nf) != (c, t, f) {
                            self.insts[i as usize].op = Op::Select(nc, nt, nf);
                            changed = true;
                        }
                    }
                    _ => {
                        if !d.known() || !can_propagate(self, &self.funcs, &effects, i) {
                            continue;
                        }
                        let mut op = self.insts[i as usize].op.clone();
                        let mut inst_changed = false;
                        map_operands(&mut op, |v| {
                            let nv = subst(self, v, &d);
                            inst_changed |= nv != v;
                            nv
                        });
                        if inst_changed {
                            self.insts[i as usize].op = op;
                            changed = true;
                        }
                    }
                }
            }
        }
        changed
    }
}
