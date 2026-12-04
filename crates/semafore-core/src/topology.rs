//! Graph topology model and the cycle rule.
//!
//! The graph may contain cycles (feedback loops), but blocking edges must form a DAG.
//! Every cycle therefore passes through at least one edge that sheds load instead of waiting,
//! which rules out backpressure deadlock by construction. The rule is checked on every
//! mutation, not only at start-up, because the topology changes while frames flow.

use crate::edge::Policy;
use std::collections::{BTreeMap, BTreeSet};

pub type NodeId = u64;
pub type EdgeId = u64;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EdgeSpec {
    pub from: NodeId,
    pub to: NodeId,
    pub policy: Policy,
    pub cap: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum TopologyError {
    #[error("unknown node {0}")]
    UnknownNode(NodeId),
    #[error("unknown edge {0}")]
    UnknownEdge(EdgeId),
    #[error(
        "blocking edge {from} -> {to} would close a cycle of blocking edges; use a feedback edge"
    )]
    BlockingCycle { from: NodeId, to: NodeId },
}

#[derive(Clone, Debug, Default)]
pub struct Topology {
    version: u64,
    nodes: BTreeMap<NodeId, String>,
    edges: BTreeMap<EdgeId, EdgeSpec>,
}

impl Topology {
    pub fn new() -> Self {
        Self::default()
    }

    /// Bumped by every successful mutation.
    pub fn version(&self) -> u64 {
        self.version
    }

    pub fn add_node(&mut self, id: NodeId, name: impl Into<String>) {
        self.nodes.insert(id, name.into());
        self.version += 1;
    }

    pub fn contains(&self, id: NodeId) -> bool {
        self.nodes.contains_key(&id)
    }

    pub fn node_name(&self, id: NodeId) -> Option<&str> {
        self.nodes.get(&id).map(String::as_str)
    }

    pub fn edge(&self, id: EdgeId) -> Option<&EdgeSpec> {
        self.edges.get(&id)
    }

    pub fn edges(&self) -> impl Iterator<Item = (EdgeId, &EdgeSpec)> {
        self.edges.iter().map(|(id, e)| (*id, e))
    }

    /// Adds an edge after checking the cycle rule.
    pub fn connect(&mut self, id: EdgeId, spec: EdgeSpec) -> Result<(), TopologyError> {
        for n in [spec.from, spec.to] {
            if !self.contains(n) {
                return Err(TopologyError::UnknownNode(n));
            }
        }
        if spec.policy.is_blocking() && self.blocking_path(spec.to, spec.from) {
            return Err(TopologyError::BlockingCycle {
                from: spec.from,
                to: spec.to,
            });
        }
        self.edges.insert(id, spec);
        self.version += 1;
        Ok(())
    }

    pub fn disconnect(&mut self, id: EdgeId) -> Result<EdgeSpec, TopologyError> {
        let spec = self
            .edges
            .remove(&id)
            .ok_or(TopologyError::UnknownEdge(id))?;
        self.version += 1;
        Ok(spec)
    }

    /// Removes a node and every incident edge. Returns the removed edge IDs.
    pub fn remove_node(&mut self, id: NodeId) -> Result<Vec<EdgeId>, TopologyError> {
        if self.nodes.remove(&id).is_none() {
            return Err(TopologyError::UnknownNode(id));
        }
        let incident: Vec<EdgeId> = self
            .edges
            .iter()
            .filter(|(_, e)| e.from == id || e.to == id)
            .map(|(eid, _)| *eid)
            .collect();
        for eid in &incident {
            self.edges.remove(eid);
        }
        self.version += 1;
        Ok(incident)
    }

    /// True if `from` reaches `to` through blocking edges only (or `from == to`).
    fn blocking_path(&self, from: NodeId, to: NodeId) -> bool {
        let mut stack = vec![from];
        let mut seen = BTreeSet::new();
        while let Some(n) = stack.pop() {
            if n == to {
                return true;
            }
            if !seen.insert(n) {
                continue;
            }
            stack.extend(
                self.edges
                    .values()
                    .filter(|e| e.from == n && e.policy.is_blocking())
                    .map(|e| e.to),
            );
        }
        false
    }

    /// Checks the invariant over the whole graph. Used by tests.
    pub fn blocking_edges_are_acyclic(&self) -> bool {
        // Kahn's algorithm over blocking edges only.
        let mut indegree: BTreeMap<NodeId, usize> = self.nodes.keys().map(|n| (*n, 0)).collect();
        let blocking: Vec<&EdgeSpec> = self
            .edges
            .values()
            .filter(|e| e.policy.is_blocking())
            .collect();
        for e in &blocking {
            *indegree.entry(e.to).or_default() += 1;
        }
        let mut ready: Vec<NodeId> = indegree
            .iter()
            .filter(|(_, d)| **d == 0)
            .map(|(n, _)| *n)
            .collect();
        let mut visited = 0;
        while let Some(n) = ready.pop() {
            visited += 1;
            for e in blocking.iter().filter(|e| e.from == n) {
                let d = indegree.get_mut(&e.to).expect("node exists");
                *d -= 1;
                if *d == 0 {
                    ready.push(e.to);
                }
            }
        }
        visited == indegree.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::time::Duration;

    fn spec(from: NodeId, to: NodeId, policy: Policy) -> EdgeSpec {
        EdgeSpec {
            from,
            to,
            policy,
            cap: 4,
        }
    }

    #[test]
    fn blocking_cycle_is_refused_but_feedback_is_allowed() {
        let mut t = Topology::new();
        for n in 1..=3 {
            t.add_node(n, format!("n{n}"));
        }
        t.connect(1, spec(1, 2, Policy::Block)).unwrap();
        t.connect(2, spec(2, 3, Policy::Block)).unwrap();
        assert_eq!(
            t.connect(3, spec(3, 1, Policy::Block)),
            Err(TopologyError::BlockingCycle { from: 3, to: 1 })
        );
        t.connect(3, spec(3, 1, Policy::Latest)).unwrap();
        assert!(t.blocking_edges_are_acyclic());
        assert_eq!(
            t.connect(4, spec(2, 2, Policy::Block)),
            Err(TopologyError::BlockingCycle { from: 2, to: 2 })
        );
    }

    #[test]
    fn remove_node_drops_incident_edges_and_bumps_version() {
        let mut t = Topology::new();
        t.add_node(1, "a");
        t.add_node(2, "b");
        t.connect(1, spec(1, 2, Policy::Block)).unwrap();
        let v = t.version();
        assert_eq!(t.remove_node(2).unwrap(), vec![1]);
        assert!(t.version() > v);
        assert!(t.edge(1).is_none());
    }

    proptest! {
        /// Whatever sequence of edges is attempted, accepted blocking edges stay acyclic.
        #[test]
        fn blocking_edges_stay_acyclic(ops in prop::collection::vec((0u64..6, 0u64..6, any::<bool>()), 0..60)) {
            let mut t = Topology::new();
            for n in 0..6 { t.add_node(n, "n"); }
            for (i, (from, to, block)) in ops.into_iter().enumerate() {
                let policy = if block { Policy::Block } else { Policy::Sample(Duration::from_millis(5)) };
                let _ = t.connect(i as EdgeId, spec(from, to, policy));
                prop_assert!(t.blocking_edges_are_acyclic());
            }
        }
    }
}
