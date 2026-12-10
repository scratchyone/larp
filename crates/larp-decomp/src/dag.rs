//! `ExprDag`: the IR-agnostic value graph that the fact engine ([`crate::facts`]), the idiom
//! rules ([`crate::idiom`]) and HOME-2988's e-graph superoptimiser share.
//!
//! A node is one scalar value: an operation of DIR ([`crate::ir::Op`], same semantics), a
//! `Phi` (join of its args at a control-flow merge or loop head; args may point forward,
//! so the graph may be cyclic through phis only), or an `Input` (any value the graph does
//! not model: memory reads, system values, ops the adapter keeps opaque). Facts and rules
//! never look at anything but the node, its type and its args, so the same engine runs
//! on DIR (through its adapter) and on larp-shader's machine SSA ([`crate::isa_dag`]).
//!
//! E-graph boundary (agreed shape, HOME-2988): `optimize(&ExprDag, &FactTable) ->
//! Option<(ExprDag, Vec<RuleId>)>`; an e-graph treats `Phi` and `Input` as leaves and only
//! rewrites acyclic subgraphs.

use crate::ir::{Op, Scalar};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub u32);

impl NodeId {
    pub fn ix(self) -> usize {
        self.0 as usize
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NodeOp {
    /// A DIR op on scalar operands (constants: `Op::Const(vec![bits])`).
    Ir(Op),
    /// The value at a merge: one of the args.
    Phi,
    /// A value from outside the graph; `u32` is the producer's key (DIR value id, ISA
    /// value id), opaque to facts.
    Input(u32),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Node {
    pub op: NodeOp,
    pub ty: Scalar,
    pub args: Vec<NodeId>,
    /// Same value in every lane of the wave (SGPR origin, uniform dataflow).
    pub uniform: bool,
}

/// How the target treats f32 denormals. Facts are sound for every listed mode; rules are
/// proven per mode (`rules/*.smt2` take it as a parameter). DXIL modules with "any" denorm
/// mode run on a driver that picks one; the proofs assume the pick is consistent within a
/// shader (comparisons and arithmetic flush alike).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Denorm {
    #[default]
    Any,
    Preserve,
    Ftz,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ExprDag {
    pub nodes: Vec<Node>,
    /// Values observed outside the graph (stores, exports, branch conditions): what a
    /// rewrite must preserve.
    pub roots: Vec<NodeId>,
    pub denorm: Denorm,
}

impl ExprDag {
    pub fn push(&mut self, op: NodeOp, ty: Scalar, args: Vec<NodeId>, uniform: bool) -> NodeId {
        self.nodes.push(Node { op, ty, args, uniform });
        NodeId(self.nodes.len() as u32 - 1)
    }

    pub fn konst(&mut self, ty: Scalar, bits: u64) -> NodeId {
        self.push(NodeOp::Ir(Op::Const(vec![bits])), ty, Vec::new(), true)
    }

    pub fn input(&mut self, ty: Scalar, key: u32, uniform: bool) -> NodeId {
        self.push(NodeOp::Input(key), ty, Vec::new(), uniform)
    }

    pub fn node(&self, n: NodeId) -> &Node {
        &self.nodes[n.ix()]
    }

    pub fn const_bits(&self, n: NodeId) -> Option<u64> {
        match &self.node(n).op {
            NodeOp::Ir(Op::Const(v)) if v.len() == 1 => Some(v[0]),
            _ => None,
        }
    }

    /// For every node, the nodes that read it.
    pub fn users(&self) -> Vec<Vec<NodeId>> {
        let mut u = vec![Vec::new(); self.nodes.len()];
        for (i, n) in self.nodes.iter().enumerate() {
            for &a in &n.args {
                u[a.ix()].push(NodeId(i as u32));
            }
        }
        u
    }

    /// Whether the node is observed outside the graph.
    pub fn is_root(&self) -> Vec<bool> {
        let mut r = vec![false; self.nodes.len()];
        for &n in &self.roots {
            r[n.ix()] = true;
        }
        r
    }
}
