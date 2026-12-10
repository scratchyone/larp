//! Which runs of a list's dispatches one `DispatchGraph` could replace.
//!
//! Fed a list's commands in recorded order, the planner cuts its compute
//! dispatches into clusters a work graph can hold:
//!
//! - only small dispatches (at most [`Limits::tiny_groups`] thread groups);
//! - consecutive in the list: a draw, copy, clear or any other GPU work
//!   between two dispatches ends the cluster (a graph holds compute only);
//! - a barrier between two dispatches starts a new *level*: every
//!   dispatch after it depends on every dispatch before it. A graph keeps
//!   that order on the GPU with a join (the last group of a level sends
//!   the next level's fan-out record), so a level costs two nodes of
//!   depth, and the spec caps a graph's depth at 32
//!   (`D3D12_WORK_GRAPHS_MAX_NODE_DEPTH`): [`Limits::max_levels`] levels.
//!
//! Inside a level the title asked for no order between its dispatches (no
//! barrier), so running them as one graph launch gives them no freedom
//! they did not already have.
//!
//! Self-contained (std only), like `exec.rs`.

/// Limits of a cluster.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// The most thread groups a dispatch may run to count as small.
    pub tiny_groups: u64,
    /// The most levels one graph holds: (32 - 1) / 2 with a fan-out and a
    /// leaf node per level and a sink after the last.
    pub max_levels: u32,
    /// The most dispatches one graph launch takes.
    pub max_dispatches: u32,
    /// The fewest dispatches worth a graph launch.
    pub min_dispatches: u32,
}

impl Default for Limits {
    fn default() -> Self {
        Self { tiny_groups: 128, max_levels: 15, max_dispatches: 4096, min_dispatches: 2 }
    }
}

/// One cluster: what a single `DispatchGraph` would launch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cluster {
    pub dispatches: u32,
    pub levels: u32,
    /// Distinct pipelines (the leaf nodes the graph needs).
    pub pipelines: u32,
    /// Hash of the pipelines in order with their levels: equal for a
    /// cluster a made graph could run again with new records.
    pub signature: u64,
}

/// Why a cluster ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// Other GPU work, the list's end or a large dispatch.
    Work,
    /// [`Limits::max_levels`] reached.
    Depth,
    /// [`Limits::max_dispatches`] reached.
    Size,
}

#[derive(Default)]
struct Open {
    dispatches: u32,
    levels: u32,
    pipelines: Vec<u64>,
    signature: u64,
    barrier: bool,
}

/// Running totals of what the planner saw.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Totals {
    pub dispatches: u64,
    pub small: u64,
    /// Small dispatches inside clusters.
    pub clustered: u64,
    pub clusters: u64,
    /// Clusters of one level: no barrier inside.
    pub flat: u64,
    pub levels: u64,
    pub pipelines: u64,
    /// Clusters cut at the depth or size limit.
    pub cut: u64,
}

impl Totals {
    pub fn add(&mut self, o: &Totals) {
        self.dispatches += o.dispatches;
        self.small += o.small;
        self.clustered += o.clustered;
        self.clusters += o.clusters;
        self.flat += o.flat;
        self.levels += o.levels;
        self.pipelines += o.pipelines;
        self.cut += o.cut;
    }
}

/// One list's planner.
#[derive(Default)]
pub struct Planner {
    limits: Limits,
    open: Open,
    pub totals: Totals,
}

const FNV: u64 = 0x100_0000_01b3;

fn mix(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(FNV)
}

impl Planner {
    pub fn new(limits: Limits) -> Self {
        Self { limits, ..Self::default() }
    }

    /// A dispatch of `pipeline` running `groups` thread groups. Returns the
    /// cluster it ended, if any.
    pub fn dispatch(&mut self, pipeline: u64, groups: u64) -> Option<(Cluster, End)> {
        self.totals.dispatches += 1;
        if groups == 0 || groups > self.limits.tiny_groups {
            return self.close(End::Work);
        }
        self.totals.small += 1;
        let mut ended = None;
        if self.open.dispatches > 0 {
            if self.open.dispatches >= self.limits.max_dispatches {
                ended = self.close(End::Size);
            } else if self.open.barrier && self.open.levels >= self.limits.max_levels {
                ended = self.close(End::Depth);
            }
        }
        let o = &mut self.open;
        if o.dispatches == 0 {
            *o = Open { levels: 1, signature: 0xcbf2_9ce4_8422_2325, ..Open::default() };
        } else if o.barrier {
            o.levels += 1;
        }
        o.barrier = false;
        o.dispatches += 1;
        if !o.pipelines.contains(&pipeline) {
            o.pipelines.push(pipeline);
        }
        o.signature = mix(mix(o.signature, pipeline), u64::from(o.levels));
        ended
    }

    /// A barrier: the next dispatch depends on every one before it.
    pub fn barrier(&mut self) {
        if self.open.dispatches > 0 {
            self.open.barrier = true;
        }
    }

    /// GPU work that is not a dispatch, or the list's end.
    pub fn work(&mut self) -> Option<(Cluster, End)> {
        self.close(End::Work)
    }

    fn close(&mut self, why: End) -> Option<(Cluster, End)> {
        let o = std::mem::take(&mut self.open);
        if o.dispatches < self.limits.min_dispatches.max(1) {
            return None;
        }
        let c = Cluster { dispatches: o.dispatches, levels: o.levels, pipelines: o.pipelines.len() as u32, signature: o.signature };
        let t = &mut self.totals;
        t.clustered += u64::from(c.dispatches);
        t.clusters += 1;
        t.flat += u64::from(c.levels == 1);
        t.levels += u64::from(c.levels);
        t.pipelines += u64::from(c.pipelines);
        t.cut += u64::from(why != End::Work);
        Some((c, why))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(p: &mut Planner, script: &str) -> Vec<Cluster> {
        let mut out = Vec::new();
        for c in script.split_whitespace() {
            let ended = match c {
                "|" => {
                    p.barrier();
                    None
                }
                "w" => p.work(),
                "B" => p.dispatch(99, 10_000),
                d => p.dispatch(d.parse().unwrap(), 1),
            };
            out.extend(ended.map(|e| e.0));
        }
        out.extend(p.work().map(|e| e.0));
        out
    }

    #[test]
    fn independent_run_is_one_flat_cluster() {
        let mut p = Planner::default();
        let c = run(&mut p, "1 2 1 3 3 2");
        assert_eq!(c.len(), 1);
        assert_eq!((c[0].dispatches, c[0].levels, c[0].pipelines), (6, 1, 3));
        assert_eq!(p.totals.flat, 1);
    }

    #[test]
    fn barriers_make_levels() {
        let mut p = Planner::default();
        let c = run(&mut p, "1 2 | 3 | | 4 5 |");
        assert_eq!(c.len(), 1);
        assert_eq!((c[0].dispatches, c[0].levels), (5, 3));
    }

    #[test]
    fn other_work_and_large_dispatches_cut() {
        let mut p = Planner::default();
        let c = run(&mut p, "1 2 w 3 B 4 5 6");
        assert_eq!(c.iter().map(|c| c.dispatches).collect::<Vec<_>>(), [2, 3]);
        assert_eq!(p.totals.dispatches, 7);
        assert_eq!(p.totals.small, 6);
        assert_eq!(p.totals.clustered, 5);
    }

    #[test]
    fn single_dispatches_are_not_clusters() {
        let mut p = Planner::default();
        assert!(run(&mut p, "1 w 2 | w 3").is_empty());
        assert_eq!(p.totals.clusters, 0);
    }

    #[test]
    fn depth_limit_cuts() {
        let mut p = Planner::new(Limits { max_levels: 2, ..Limits::default() });
        let c = run(&mut p, "1 | 2 | 3 4 | 5");
        assert_eq!(c.iter().map(|c| (c.dispatches, c.levels)).collect::<Vec<_>>(), [(2, 2), (3, 2)]);
        assert_eq!(p.totals.cut, 1);
    }

    #[test]
    fn size_limit_cuts() {
        let mut p = Planner::new(Limits { max_dispatches: 3, ..Limits::default() });
        let c = run(&mut p, "1 1 1 1 1");
        assert_eq!(c.iter().map(|c| c.dispatches).collect::<Vec<_>>(), [3, 2]);
    }

    #[test]
    fn signature_follows_pipelines_and_levels() {
        let sig = |s: &str| run(&mut Planner::default(), s)[0].signature;
        assert_eq!(sig("1 2 | 3"), sig("1 2 | 3"));
        assert_ne!(sig("1 2 | 3"), sig("1 2 3"));
        assert_ne!(sig("1 2 3"), sig("2 1 3"));
    }
}
