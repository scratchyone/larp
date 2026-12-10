//! DIR ([`Function`]) → [`ExprDag`]: rebuilds SSA over DIR's `Var`s (a `Phi` per variable at
//! every join and loop head) so the fact engine and the idiom rules run on the lifted
//! program. Scalars of the modelled types map 1:1 (`NodeId` per DIR value in `map`);
//! vectors and other types are `Input` leaves (⊤ facts). Values read by effects, branch
//! conditions and loop-carried variables are roots.

use std::collections::HashMap;

use crate::dag::{ExprDag, NodeId, NodeOp};
use crate::ir::{Function, Op, Region, Uniformity, V, Var};

pub struct DirDag {
    pub dag: ExprDag,
    /// DIR value → node.
    pub map: HashMap<V, NodeId>,
}

type Env = HashMap<Var, NodeId>;

struct Loop {
    head: Vec<(Var, NodeId)>,
    breaks: Vec<Env>,
}

struct B<'f> {
    f: &'f Function,
    d: ExprDag,
    map: HashMap<V, NodeId>,
    loops: Vec<Loop>,
}

impl B<'_> {
    fn val(&mut self, v: V) -> NodeId {
        if let Some(&n) = self.map.get(&v) {
            return n;
        }
        let info = self.f.values[v.0 as usize];
        let n = self.d.input(info.ty.scalar, v.0, info.uniformity == Uniformity::Uniform);
        self.map.insert(v, n);
        n
    }

    fn undef(&mut self, var: Var) -> NodeId {
        let ty = self.f.vars[var.0 as usize].ty.scalar;
        self.d.input(ty, u32::MAX - var.0, false)
    }

    fn join(&mut self, envs: Vec<Env>) -> Option<Env> {
        let first = envs.first()?.clone();
        if envs.len() == 1 {
            return Some(first);
        }
        let mut vars: Vec<Var> = envs.iter().flat_map(|e| e.keys().copied()).collect();
        vars.sort();
        vars.dedup();
        let mut out = Env::new();
        for var in vars {
            let mut args = Vec::new();
            for e in &envs {
                let a = match e.get(&var) {
                    Some(&n) => n,
                    None => self.undef(var),
                };
                args.push(a);
            }
            let n = if args.iter().all(|&a| a == args[0]) {
                args[0]
            } else {
                let ty = self.f.vars[var.0 as usize].ty.scalar;
                let uni = args.iter().all(|&a| self.d.node(a).uniform);
                self.d.push(NodeOp::Phi, ty, args, uni)
            };
            out.insert(var, n);
        }
        Some(out)
    }

    /// Walks `rs` from `env`; returns the env at fall-through (None if every path left).
    fn walk(&mut self, rs: &[Region], mut env: Env) -> Option<Env> {
        for r in rs {
            match r {
                Region::Block(insts) => {
                    for i in insts {
                        match &i.op {
                            Op::VarSet(var) => {
                                let x = self.val(i.args[0]);
                                env.insert(*var, x);
                            }
                            Op::VarGet(var) => {
                                let x = match env.get(var) {
                                    Some(&n) => n,
                                    None => self.undef(*var),
                                };
                                if let Some(dst) = i.dst {
                                    self.map.insert(dst, x);
                                }
                            }
                            op => {
                                let args: Vec<NodeId> = i.args.iter().map(|&a| self.val(a)).collect();
                                if op.has_effect() || i.dst.is_none() {
                                    self.d.roots.extend(args.iter().copied());
                                }
                                let Some(dst) = i.dst else { continue };
                                let info = self.f.values[dst.0 as usize];
                                let uni = info.uniformity == Uniformity::Uniform;
                                let n = if info.ty.lanes == 1 && !matches!(op, Op::Machine(_)) && !op.has_effect() {
                                    self.d.push(NodeOp::Ir(op.clone()), info.ty.scalar, args, uni)
                                } else {
                                    self.d.roots.extend(args.iter().copied());
                                    self.d.input(info.ty.scalar, dst.0, uni)
                                };
                                self.map.insert(dst, n);
                            }
                        }
                    }
                }
                Region::If { cond, then, els } => {
                    let c = self.val(*cond);
                    self.d.roots.push(c);
                    let a = self.walk(then, env.clone());
                    let b = self.walk(els, env.clone());
                    env = self.join(a.into_iter().chain(b).collect())?;
                }
                Region::Loop(body) => {
                    let mut head = Vec::new();
                    let mut henv = Env::new();
                    let mut vars: Vec<Var> = env.keys().copied().collect();
                    vars.sort();
                    for var in vars {
                        let ty = self.f.vars[var.0 as usize].ty.scalar;
                        let n = self.d.push(NodeOp::Phi, ty, vec![env[&var]], false);
                        head.push((var, n));
                        henv.insert(var, n);
                    }
                    self.loops.push(Loop { head, breaks: Vec::new() });
                    let end = self.walk(body, henv);
                    if let Some(e) = end {
                        self.cont(e);
                    }
                    let l = self.loops.pop().expect("loop");
                    for &(_, n) in &l.head {
                        let uni = self.d.node(n).args.iter().all(|&a| self.d.node(a).uniform);
                        self.d.nodes[n.ix()].uniform = uni;
                    }
                    env = self.join(l.breaks)?;
                }
                Region::Break => {
                    self.loops.last_mut().expect("break outside a loop").breaks.push(env);
                    return None;
                }
                Region::Continue => {
                    self.cont(env);
                    return None;
                }
                Region::Return | Region::Discard => return None,
            }
        }
        Some(env)
    }

    fn cont(&mut self, e: Env) {
        let head = self.loops.last().expect("continue outside a loop").head.clone();
        for (var, n) in head {
            let a = match e.get(&var) {
                Some(&x) => x,
                None => self.undef(var),
            };
            self.d.nodes[n.ix()].args.push(a);
        }
    }
}

pub fn build(f: &Function) -> DirDag {
    let mut b = B { f, d: ExprDag::default(), map: HashMap::new(), loops: Vec::new() };
    b.walk(&f.body, Env::new());
    DirDag { dag: b.d, map: b.map }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Inst, Origin, Ty, VarKind};

    fn inst(f: &mut Function, op: Op, ty: Ty, args: Vec<V>) -> (Inst, V) {
        let v = f.new_value(ty, Uniformity::Varying);
        (Inst { op, ty, dst: Some(v), args, origin: Origin::NONE }, v)
    }

    #[test]
    fn loop_counter_through_vars() {
        // x = 0.0; loop { x = x * 0.5 legacy y; if c break }; use legacy(x, z)
        let mut f = Function::new(false);
        let var = f.new_var(Ty::F32, VarKind::Flag);
        let (k0, z0) = inst(&mut f, Op::Const(vec![0]), Ty::F32, vec![]);
        let set0 = Inst { op: Op::VarSet(var), ty: Ty::VOID, dst: None, args: vec![z0], origin: Origin::NONE };
        let (g, x) = inst(&mut f, Op::VarGet(var), Ty::F32, vec![]);
        let (kh, h) = inst(&mut f, Op::Const(vec![u64::from(0.5f32.to_bits())]), Ty::F32, vec![]);
        let (ki, ii) = inst(&mut f, Op::SysVal(crate::ir::SysVal::Input { reg: larp_shader::ir::Reg::V(0) }), Ty::I32, vec![]);
        let (cv, fi) = inst(&mut f, Op::IToF { signed: false }, Ty::F32, vec![ii]);
        let (m, mv) = inst(&mut f, Op::MulLegacy, Ty::F32, vec![x, h]);
        let (a, av) = inst(&mut f, Op::FAdd, Ty::F32, vec![mv, fi]);
        let set1 = Inst { op: Op::VarSet(var), ty: Ty::VOID, dst: None, args: vec![av], origin: Origin::NONE };
        let (kc, c) = inst(&mut f, Op::SysVal(crate::ir::SysVal::Input { reg: larp_shader::ir::Reg::V(0) }), Ty::I1, vec![]);
        let (g2, x2) = inst(&mut f, Op::VarGet(var), Ty::F32, vec![]);
        let (l2, l2v) = inst(&mut f, Op::MulLegacy, Ty::F32, vec![x2, fi]);
        let st = Inst { op: Op::Export { target: crate::ir::ExpTarget(0), en: 1, compr: false, done: true, vm: false }, ty: Ty::VOID, dst: None, args: vec![l2v], origin: Origin::NONE };
        f.body = vec![
            Region::Block(vec![k0, set0, kh, ki, cv]),
            Region::Loop(vec![
                Region::Block(vec![g, m, a, set1, kc]),
                Region::If { cond: c, then: vec![Region::Break], els: vec![] },
            ]),
            Region::Block(vec![g2, l2, st]),
        ];
        let d = build(&f);
        let t = crate::facts::solve(&d.dag);
        crate::facts::check(&d.dag, &t).unwrap();
        // x ≥ 0, finite? x grows unboundedly (+Inf after widening) but never negative/NaN:
        let fx = t.get(d.map[&x2]).f();
        assert!(!fx.nan && !fx.sign_neg(), "{fx:?}");
        let rws = crate::idiom::find(&d.dag, &t);
        // legacy(x, 0.5): x ≥ +0 and 0.5 finite positive → native
        assert!(rws.iter().any(|r| r.node == d.map[&mv] && r.rule == crate::idiom::LM_NATIVE), "{rws:?}");
        let _ = l2v;
        // and the DIR rewrite turns that legacy product into a plain FMul
        let mut f2 = f.clone();
        let rw = crate::idiom::rewrite_function(&mut f2);
        assert!(rw.log.iter().any(|&(r, v)| r == crate::idiom::LM_NATIVE && v == mv));
        assert!(f2.insts().iter().any(|i| i.dst == Some(mv) && i.op == Op::FMul));
    }
}
