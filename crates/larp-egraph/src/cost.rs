//! Cost models and extraction.
//!
//! [`Cost::dxil`] counts DXIL instructions, the proxy larp's census uses for
//! driver compile time (Σ ins^1.12). A Blackwell table (issue cost per SASS
//! instruction the NVIDIA back-end actually emits for each form, measured by
//! a probe) slots in through [`Cost::table`].

use std::collections::HashMap;

use egg::{CostFunction, Extractor, Id, Language};

use crate::{DagNode, EG, ExprDag, Kind, L, parse};

#[derive(Clone, Debug)]
pub struct Cost {
    /// Cost per operation name (`add`, `fmul`, `icmp.eq`, `select`, ...).
    pub table: HashMap<String, f64>,
    /// Cost of an operation the table doesn't name.
    pub default_op: f64,
    /// Cost of a pure intrinsic call.
    pub call: f64,
}

impl Cost {
    /// One per DXIL instruction.
    pub fn dxil() -> Cost {
        Cost { table: HashMap::new(), default_op: 1.0, call: 1.0 }
    }

    pub fn of(&self, kind: &Kind) -> f64 {
        match kind {
            Kind::Leaf(_) | Kind::Const(_) => 0.0,
            Kind::Call(..) => self.call,
            Kind::Op(o) => self.table.get(o.as_str()).copied().unwrap_or(self.default_op),
        }
    }

    /// The DAG's cost, each reachable node counted once.
    pub fn dag_cost(&self, dag: &ExprDag) -> f64 {
        let mut seen = vec![false; dag.nodes.len()];
        let mut stack: Vec<usize> = dag.roots.clone();
        let mut c = 0.0;
        while let Some(i) = stack.pop() {
            if std::mem::replace(&mut seen[i], true) {
                continue;
            }
            c += self.of(&dag.nodes[i].kind);
            stack.extend(&dag.nodes[i].args);
        }
        c
    }
}

struct TreeCost<'a>(&'a Cost);

impl CostFunction<L> for TreeCost<'_> {
    type Cost = f64;
    fn cost<C>(&mut self, enode: &L, mut costs: C) -> f64
    where
        C: FnMut(Id) -> f64,
    {
        let info = parse(enode.op.as_str()).expect("op");
        // a small per-node epsilon keeps ties toward smaller terms
        self.0.of(&info.kind) + 1e-6 + enode.args.iter().map(|&a| costs(a)).sum::<f64>()
    }
}

/// The cheapest term per root (by tree cost), emitted as one shared DAG.
pub fn extract(eg: &EG, roots: &[Id], cost: &Cost) -> ExprDag {
    let ex = Extractor::new(eg, TreeCost(cost));
    let mut out = ExprDag::default();
    let mut memo: HashMap<Id, usize> = HashMap::new();
    fn emit(eg: &EG, ex: &Extractor<TreeCost<'_>, L, crate::An>, id: Id, out: &mut ExprDag, memo: &mut HashMap<Id, usize>) -> usize {
        let id = eg.find(id);
        if let Some(&i) = memo.get(&id) {
            return i;
        }
        let n = ex.find_best_node(id).clone();
        let args: Vec<usize> = n.children().iter().map(|&c| emit(eg, ex, c, out, memo)).collect();
        let info = parse(n.op.as_str()).expect("op");
        out.nodes.push(DagNode { ty: info.ty, kind: info.kind, args });
        let i = out.nodes.len() - 1;
        memo.insert(id, i);
        i
    }
    for &r in roots {
        let i = emit(eg, &ex, r, &mut out, &mut memo);
        out.roots.push(i);
    }
    out
}
