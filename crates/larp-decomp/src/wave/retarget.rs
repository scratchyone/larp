//! The wave64 → wave32 rewrite on DIR. A [`Function`] lifted from a console wave64 program
//! has lane ops whose meaning is "over the 64 lanes"; this pass returns the same function at
//! wave32 when every lane op either does not cross the 32-lane halves or crosses only in a
//! form proven per-half exact, with the obligations for T4. Otherwise it refuses with the
//! reason (the program keeps today's form).
//!
//! Rewrites:
//! * lane-independent / half-local → `wave64 = false`, nothing else changes;
//! * `if any(x) { if x { R } }` (the skip the console compiler puts around a per-lane `if`)
//!   → `if x { R }`: the outer test is only an EXEC-zero skip, exact at any wave width when
//!   the outer then-part has nothing but the inner `if` and pure values;
//! * an integer commutative atomic whose operand is a wave count (`ActiveCount`, or
//!   `BitCount(Ballot)`) with its return unused → the half count
//!   ([`Assumption::CommutativeAtomic`]).
//!
//! Everything else that crosses the halves is refused.

use std::collections::{HashMap, HashSet};

use super::plan::{Assumption, Obligation};
use crate::ir::{AtomicOp, Function, Inst, LaneShuffle, Op, Region, Space, Ty, Uniformity, V};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Retargeted {
    pub function: Function,
    pub obligations: Vec<Obligation>,
    /// `if any(x)` skips folded away.
    pub skips_removed: usize,
}

/// What a DIR value carries across the halves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Cross {
    /// any / all / ballot of a per-lane bool
    any: bool,
    /// a count of lanes (ActiveCount, BitCount of a ballot)
    count: bool,
    /// anything else that reads other lanes across the halves
    other: bool,
}

impl Cross {
    fn none(self) -> bool {
        !self.any && !self.count && !self.other
    }
    fn or(self, o: Cross) -> Cross {
        Cross { any: self.any || o.any, count: self.count || o.count, other: self.other || o.other }
    }
}

fn half_local(s: &LaneShuffle) -> bool {
    // DPP16 / DPP8 / swizzle / permlane16(x16) / bpermute: within 32 aligned lanes on GFX10.
    !matches!(s, LaneShuffle::Permute { backward: false })
}

fn varying(f: &Function, v: V) -> bool {
    f.values.get(v.0 as usize).is_none_or(|i| i.uniformity != Uniformity::Uniform)
}

fn cross_of(args: &[V], cross: &HashMap<V, Cross>) -> Cross {
    args.iter().fold(Cross::default(), |a, v| a.or(cross.get(v).copied().unwrap_or_default()))
}

/// Retargets `f` (lifted from a wave64 program). `shared_lds`: the group has more than 32
/// threads and LDS, so an LDS load may read what the other half wrote with no barrier.
pub fn retarget(f: &Function, shared_lds: bool) -> Result<Retargeted, &'static str> {
    let mut out = f.clone();
    if !f.wave64 {
        return Ok(Retargeted { function: out, obligations: Vec::new(), skips_removed: 0 });
    }
    // 1. what each value carries (over the instruction list to a fixpoint: DIR is SSA with
    // variables for merges; a VarSet's variable carries its argument's, read back by VarGet)
    let insts = f.insts();
    let mut cross: HashMap<V, Cross> = HashMap::new();
    let mut var_cross: HashMap<u32, Cross> = HashMap::new();
    let mut half_reads = 0usize;
    for round in 0..8 {
        let before = (cross.clone(), var_cross.clone());
        for i in &insts {
            let mut c = cross_of(&i.args, &cross);
            match &i.op {
                Op::WaveAny | Op::WaveAll | Op::Ballot => c.any = true,
                Op::ActiveCount => c.count = true,
                Op::BitCount if i.args.iter().any(|a| cross.get(a).is_some_and(|x| x.any)) => c.count = true,
                Op::ReadFirstLane if i.args.first().is_some_and(|&a| varying(f, a)) => c.other = true,
                Op::ReadFirstLane => {}
                Op::ReadLane | Op::WriteLane | Op::FirstActiveLane | Op::ReadFirstWhere => c.other = true,
                Op::WaveMax => c.count = true,
                // the console lane (0..64) is 32·half + the host lane: not rewritten here
                Op::LaneId => return Err("a console lane id (needs the half's number)"),
                Op::DppWrites(s) if half_local(s) => {}
                Op::DppWrites(_) => c.other = true,
                Op::Lanes(s) if half_local(s) => half_reads += usize::from(round == 0),
                Op::Lanes(_) => c.other = true,
                Op::Derivative { .. } | Op::QuadAny => half_reads += usize::from(round == 0),
                Op::Load { space: Space::Lds, .. } if shared_lds => c.other = true,
                Op::Machine(m) => {
                    let n = m.name().unwrap_or("");
                    if n.contains("lane") || n.contains("mbcnt") || n.contains("permute") || n.starts_with("s_bcnt")
                        || n.starts_with("s_ff") || n.contains("saveexec")
                    {
                        return Err("a machine op that reads other lanes");
                    }
                }
                Op::VarGet(var) => c = c.or(var_cross.get(&var.0).copied().unwrap_or_default()),
                Op::VarSet(var) => {
                    let e = var_cross.entry(var.0).or_default();
                    *e = e.or(c);
                }
                _ => {}
            }
            if let Some(d) = i.dst
                && !c.none()
            {
                cross.insert(d, c);
            }
        }
        if (cross.clone(), var_cross.clone()) == before {
            break;
        }
    }
    let mut obligations = vec![Obligation::LaneMap];
    if half_reads > 0 {
        obligations.push(Obligation::HalfLocal { reads: half_reads });
    }
    // 2. sinks: every effect and every branch condition
    let defs: HashMap<V, Inst> = insts.iter().filter_map(|i| i.dst.map(|d| (d, (*i).clone()))).collect();
    let mut skips = 0usize;
    sinks(&mut out.body, &cross, &defs, &mut obligations, &mut skips, f)?;
    // 3. the function is now one of 32 lanes; ballots are 32-bit
    out.wave64 = false;
    let mut retype: HashSet<V> = HashSet::new();
    walk(&mut out.body, &mut |i: &mut Inst| {
        if matches!(i.op, Op::Ballot) && i.ty == Ty::I64 {
            i.ty = Ty::I32;
            if let Some(d) = i.dst {
                retype.insert(d);
            }
        }
    });
    for v in retype {
        out.values[v.0 as usize].ty = Ty::I32;
    }
    Ok(Retargeted { function: out, obligations, skips_removed: skips })
}

fn walk(rs: &mut [Region], g: &mut dyn FnMut(&mut Inst)) {
    for r in rs {
        match r {
            Region::Block(is) => is.iter_mut().for_each(&mut *g),
            Region::If { then, els, .. } => {
                walk(then, g);
                walk(els, g);
            }
            Region::Loop(b) => walk(b, g),
            _ => {}
        }
    }
}

fn pure_block(r: &Region) -> bool {
    matches!(r, Region::Block(is) if is.iter().all(|i| !i.op.has_effect()))
}

fn sinks(
    rs: &mut Vec<Region>,
    cross: &HashMap<V, Cross>,
    defs: &HashMap<V, Inst>,
    obl: &mut Vec<Obligation>,
    skips: &mut usize,
    f: &Function,
) -> Result<(), &'static str> {
    let mut k = 0;
    while k < rs.len() {
        let mut replace: Option<Vec<Region>> = None;
        match &mut rs[k] {
            Region::Block(is) => {
                for (n, i) in is.iter().enumerate() {
                    let c = cross_of(&i.args, cross);
                    if c.none() || !i.op.has_effect() || matches!(i.op, Op::VarSet(_)) {
                        continue;
                    }
                    if c.other || c.any {
                        return Err("a cross-half value reaches an effect");
                    }
                    match &i.op {
                        Op::Atomic { op, ret: false, space, .. }
                            if !matches!(space, Space::Lds)
                                && matches!(
                                    op,
                                    AtomicOp::Add | AtomicOp::Or | AtomicOp::And | AtomicOp::Xor | AtomicOp::UMin
                                        | AtomicOp::UMax | AtomicOp::SMin | AtomicOp::SMax
                                )
                                && i.args.last().is_some_and(|&d| !f.ty(d).scalar.is_float()) =>
                        {
                            obl.push(Obligation::HalfAtomic {
                                block: i.origin.block as usize,
                                inst: n,
                                op: "atomic",
                                assumption: Assumption::CommutativeAtomic,
                            });
                        }
                        _ => return Err("a wave count reaches an effect other than an unused commutative integer atomic"),
                    }
                }
            }
            Region::If { cond, then, els } => {
                let c = cross.get(cond).copied().unwrap_or_default();
                if c.other || c.count {
                    return Err("a branch on a lane read or a wave count");
                }
                if c.any {
                    // the console compiler's skip: if any(x) { [pure] if x { .. } [pure] }
                    let inner = defs.get(cond).filter(|d| matches!(d.op, Op::WaveAny)).and_then(|d| d.args.first().copied());
                    let skip = els.is_empty()
                        && inner.is_some()
                        && then.iter().filter(|r| !pure_block(r)).count() == 1
                        && then.iter().any(|r| matches!(r, Region::If { cond: c2, els: e2, .. } if Some(*c2) == inner && e2.is_empty()));
                    if !skip {
                        return Err("a wave-wide branch that is not the skip of a per-lane branch");
                    }
                    *skips += 1;
                    replace = Some(std::mem::take(then));
                } else {
                    sinks(then, cross, defs, obl, skips, f)?;
                    sinks(els, cross, defs, obl, skips, f)?;
                }
            }
            Region::Loop(body) => sinks(body, cross, defs, obl, skips, f)?,
            _ => {}
        }
        if let Some(mut new) = replace {
            // the skip's then-part takes its place; look at it again (its inner `if`)
            sinks(&mut new, cross, defs, obl, skips, f)?;
            let n = new.len();
            rs.splice(k..=k, new);
            k += n;
        } else {
            k += 1;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Cc, Origin};

    struct B {
        f: Function,
    }

    impl B {
        fn new() -> B {
            B { f: Function::new(true) }
        }
        fn inst(&mut self, op: Op, ty: Ty, args: &[V], u: Uniformity) -> (Inst, V) {
            let dst = (!ty.is_void()).then(|| self.f.new_value(ty, u));
            (Inst { op, ty, dst, args: args.to_vec(), origin: Origin::NONE }, dst.unwrap_or(V(u32::MAX)))
        }
        fn store(&mut self, addr: V, data: V) -> Inst {
            let op = Op::Store { space: Space::Global, name: "global_store_dword", addr: crate::ir::Addr::default(), format: None, glc: false, slc: false, dlc: false };
            self.inst(op, Ty::VOID, &[addr, data], Uniformity::Uniform).0
        }
        /// lane id, constant 5, lane < 5
        fn lane_lt5(&mut self) -> (Vec<Inst>, V, V) {
            let (id, idv) = self.inst(Op::SysVal(crate::ir::SysVal::Input { reg: larp_shader::ir::Reg::V(0) }), Ty::I32, &[], Uniformity::Varying);
            let (k, kv) = self.inst(Op::Const(vec![5]), Ty::I32, &[], Uniformity::Uniform);
            let (x, xv) = self.inst(Op::ICmp(Cc::ULt), Ty::I1, &[idv, kv], Uniformity::Varying);
            (vec![id, k, x], idv, xv)
        }
    }

    /// Lane-independent: each lane stores its id. Plain wave32.
    #[test]
    fn lane_independent_is_plain_wave32() {
        let mut b = B::new();
        let (id, idv) = b.inst(Op::SysVal(crate::ir::SysVal::Input { reg: larp_shader::ir::Reg::V(0) }), Ty::I32, &[], Uniformity::Varying);
        let s = b.store(idv, idv);
        b.f.body = vec![Region::Block(vec![id, s])];
        let r = retarget(&b.f, false).expect("retarget");
        assert!(!r.function.wave64);
        assert_eq!(r.obligations, vec![Obligation::LaneMap]);
    }

    /// DPP row shift: half-local, wave32 with a HalfLocal obligation.
    #[test]
    fn dpp_row_is_half_local() {
        let mut b = B::new();
        let (id, idv) = b.inst(Op::SysVal(crate::ir::SysVal::Input { reg: larp_shader::ir::Reg::V(0) }), Ty::I32, &[], Uniformity::Varying);
        let dpp = LaneShuffle::Dpp { ctrl: 0x111, row_mask: 0xF, bank_mask: 0xF, bound_ctrl: true, fi: false };
        let (sh, shv) = b.inst(Op::Lanes(dpp), Ty::I32, &[idv, idv], Uniformity::Varying);
        let s = b.store(idv, shv);
        b.f.body = vec![Region::Block(vec![id, sh, s])];
        let r = retarget(&b.f, false).expect("retarget");
        assert!(r.obligations.contains(&Obligation::HalfLocal { reads: 1 }));
    }

    /// `ds_permute` (push) crosses the halves: refused.
    #[test]
    fn permute_push_is_refused() {
        let mut b = B::new();
        let (id, idv) = b.inst(Op::SysVal(crate::ir::SysVal::Input { reg: larp_shader::ir::Reg::V(0) }), Ty::I32, &[], Uniformity::Varying);
        let (sh, shv) = b.inst(Op::Lanes(LaneShuffle::Permute { backward: false }), Ty::I32, &[idv, idv], Uniformity::Varying);
        let s = b.store(idv, shv);
        b.f.body = vec![Region::Block(vec![id, sh, s])];
        assert!(retarget(&b.f, false).is_err());
    }

    /// `if any(x) { if x { store } }` folds to `if x { store }`.
    #[test]
    fn any_skip_around_per_lane_if_folds() {
        let mut b = B::new();
        let (mut head, idv, xv) = b.lane_lt5();
        let (any, anyv) = b.inst(Op::WaveAny, Ty::I1, &[xv], Uniformity::Uniform);
        head.push(any);
        let s = b.store(idv, idv);
        b.f.body = vec![
            Region::Block(head),
            Region::If {
                cond: anyv,
                then: vec![Region::If { cond: xv, then: vec![Region::Block(vec![s])], els: vec![] }],
                els: vec![],
            },
        ];
        let r = retarget(&b.f, false).expect("retarget");
        assert_eq!(r.skips_removed, 1);
        assert!(matches!(&r.function.body[1], Region::If { cond, .. } if *cond == xv));
        assert!(!r.function.wave64);
    }

    /// `if any(x) { store }` (every active lane stores): refused, a half with no lane where x
    /// holds would skip the store its lanes make on the console.
    #[test]
    fn any_branch_with_unguarded_effect_is_refused() {
        let mut b = B::new();
        let (mut head, idv, xv) = b.lane_lt5();
        let (any, anyv) = b.inst(Op::WaveAny, Ty::I1, &[xv], Uniformity::Uniform);
        head.push(any);
        let s = b.store(idv, idv);
        b.f.body = vec![Region::Block(head), Region::If { cond: anyv, then: vec![Region::Block(vec![s])], els: vec![] }];
        assert!(retarget(&b.f, false).is_err());
    }

    /// A wave count into an unused global atomic add: per-half count, CommutativeAtomic.
    #[test]
    fn count_into_atomic_add_is_half_atomic() {
        let mut b = B::new();
        let (c, cv) = b.inst(Op::ActiveCount, Ty::I32, &[], Uniformity::Uniform);
        let (a, av) = b.inst(Op::Const(vec![0]), Ty::I32, &[], Uniformity::Uniform);
        let op = Op::Atomic { space: Space::Global, name: "global_atomic_add", addr: crate::ir::Addr::default(), op: AtomicOp::Add, ret: false };
        let (at, _) = b.inst(op, Ty::VOID, &[av, cv], Uniformity::Uniform);
        b.f.body = vec![Region::Block(vec![c, a, at])];
        let r = retarget(&b.f, false).expect("retarget");
        assert!(r.obligations.iter().any(|o| matches!(o, Obligation::HalfAtomic { assumption: Assumption::CommutativeAtomic, .. })));
    }

    /// A float atomic add of a count is refused (float addition does not reassociate).
    #[test]
    fn count_into_float_atomic_is_refused() {
        let mut b = B::new();
        let (c, cv) = b.inst(Op::ActiveCount, Ty::F32, &[], Uniformity::Uniform);
        let (a, av) = b.inst(Op::Const(vec![0]), Ty::I32, &[], Uniformity::Uniform);
        let op = Op::Atomic { space: Space::Global, name: "global_atomic_add", addr: crate::ir::Addr::default(), op: AtomicOp::Add, ret: false };
        let (at, _) = b.inst(op, Ty::VOID, &[av, cv], Uniformity::Uniform);
        b.f.body = vec![Region::Block(vec![c, a, at])];
        assert!(retarget(&b.f, false).is_err());
    }

    /// A wave count stored as data: refused (needs a combine across the halves).
    #[test]
    fn count_stored_is_refused() {
        let mut b = B::new();
        let (c, cv) = b.inst(Op::ActiveCount, Ty::I32, &[], Uniformity::Uniform);
        let (a, av) = b.inst(Op::Const(vec![0]), Ty::I32, &[], Uniformity::Uniform);
        let s = b.store(av, cv);
        b.f.body = vec![Region::Block(vec![c, a, s])];
        assert!(retarget(&b.f, false).is_err());
    }

    /// `v_readlane` by number: refused. A varying first-lane read too; a uniform one is fine.
    #[test]
    fn lane_reads() {
        let mut b = B::new();
        let (id, idv) = b.inst(Op::SysVal(crate::ir::SysVal::Input { reg: larp_shader::ir::Reg::V(0) }), Ty::I32, &[], Uniformity::Varying);
        let (k, kv) = b.inst(Op::Const(vec![40]), Ty::I32, &[], Uniformity::Uniform);
        let (rl, rlv) = b.inst(Op::ReadLane, Ty::I32, &[idv, kv], Uniformity::Uniform);
        let s = b.store(kv, rlv);
        b.f.body = vec![Region::Block(vec![id, k, rl, s])];
        assert!(retarget(&b.f, false).is_err());

        let mut b = B::new();
        let (k, kv) = b.inst(Op::Const(vec![40]), Ty::I32, &[], Uniformity::Uniform);
        let (rf, rfv) = b.inst(Op::ReadFirstLane, Ty::I32, &[kv], Uniformity::Uniform);
        let s = b.store(kv, rfv);
        b.f.body = vec![Region::Block(vec![k, rf, s])];
        assert!(retarget(&b.f, false).is_ok());
    }

    /// An LDS load where the halves share LDS without a barrier: refused; with no sharing
    /// (a group of one host wave's worth of threads) fine.
    #[test]
    fn shared_lds_is_refused() {
        let mut b = B::new();
        let (id, idv) = b.inst(Op::SysVal(crate::ir::SysVal::Input { reg: larp_shader::ir::Reg::V(0) }), Ty::I32, &[], Uniformity::Varying);
        let op = Op::Load { space: Space::Lds, name: "ds_read_b32", addr: crate::ir::Addr::default(), format: None, glc: false, slc: false, dlc: false };
        let (ld, ldv) = b.inst(op, Ty::I32, &[idv], Uniformity::Varying);
        let s = b.store(idv, ldv);
        b.f.body = vec![Region::Block(vec![id, ld, s])];
        assert!(retarget(&b.f, true).is_err());
        assert!(retarget(&b.f, false).is_ok());
    }

    /// The console lane id is refused (its 0..64 range needs the half's number).
    #[test]
    fn lane_id_is_refused() {
        let mut b = B::new();
        let (id, idv) = b.inst(Op::LaneId, Ty::I32, &[], Uniformity::Varying);
        let s = b.store(idv, idv);
        b.f.body = vec![Region::Block(vec![id, s])];
        assert!(retarget(&b.f, false).is_err());
    }

    /// A ballot becomes 32 bits.
    #[test]
    fn ballot_is_retyped() {
        let mut b = B::new();
        let (t, tv) = b.inst(Op::Const(vec![1]), Ty::I1, &[], Uniformity::Uniform);
        let (bl, blv) = b.inst(Op::Ballot, Ty::I64, &[tv], Uniformity::Uniform);
        b.f.body = vec![Region::Block(vec![t, bl])];
        let r = retarget(&b.f, false).expect("retarget");
        assert_eq!(r.function.ty(blv), Ty::I32);
    }

    /// A cross-half value through a variable (a merge) still reaches its sink.
    #[test]
    fn through_variables() {
        let mut b = B::new();
        let var = b.f.new_var(Ty::I32, crate::ir::VarKind::Flag);
        let (c, cv) = b.inst(Op::ActiveCount, Ty::I32, &[], Uniformity::Uniform);
        let (set, _) = b.inst(Op::VarSet(var), Ty::VOID, &[cv], Uniformity::Uniform);
        let (get, gv) = b.inst(Op::VarGet(var), Ty::I32, &[], Uniformity::Uniform);
        let s = b.store(gv, gv);
        b.f.body = vec![Region::Block(vec![c, set, get, s])];
        assert!(retarget(&b.f, false).is_err());
    }
}
