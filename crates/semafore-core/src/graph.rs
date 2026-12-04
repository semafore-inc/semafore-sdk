//! Dynamic stream graph: the data plane.
//!
//! Nodes are async actors (one tokio task each) with an [`Inbox`] that merges their inbound
//! edges and an [`Outbox`] that fans out to their outbound edges. The topology can change
//! while frames flow:
//! - outbound routes are read from an `ArcSwap` snapshot, so a new connection takes effect on
//!   the next send;
//! - new inbound edges are handed to the consumer's inbox and picked up on its next receive;
//! - removing a node cancels its scope and closes its inbound edges; queued frames are counted
//!   as drops and returned in the [`RemoveReport`], never lost silently.
//!
//! Cycles are allowed through feedback edges; see [`crate::topology`] for the rule that keeps
//! backpressure deadlock impossible.

use crate::edge::{EdgeHandle, EdgeRx, EdgeStats, EdgeTx, FeedbackPolicy, Policy, TryRecv, edge};
use crate::topology::{EdgeId, EdgeSpec, NodeId, Topology, TopologyError};
use arc_swap::ArcSwap;
use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Arc;
use tokio::sync::{Notify, mpsc};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

struct Route<T> {
    edge: EdgeId,
    tx: EdgeTx<T>,
}

impl<T> Clone for Route<T> {
    fn clone(&self) -> Self {
        Self {
            edge: self.edge,
            tx: self.tx.clone(),
        }
    }
}

type Routes<T> = Arc<ArcSwap<Vec<Route<T>>>>;

/// Sending side of a node. Cloning is cheap; clones share the live route table.
pub struct Outbox<T> {
    routes: Routes<T>,
}

impl<T> Clone for Outbox<T> {
    fn clone(&self) -> Self {
        Self {
            routes: self.routes.clone(),
        }
    }
}

impl<T: Clone> Outbox<T> {
    /// Sends a copy to every current outbound edge, honouring each edge's policy.
    /// Returns how many edges queued the item. Edges closed mid-send are skipped.
    pub async fn send(&self, item: T) -> usize {
        let routes = self.routes.load_full();
        let mut queued = 0;
        for route in routes.iter() {
            if let Ok(crate::edge::Sent::Queued | crate::edge::Sent::QueuedDropping(_)) =
                route.tx.send(item.clone()).await
            {
                queued += 1;
            }
        }
        queued
    }

    /// Number of outbound edges right now.
    pub fn fan_out(&self) -> usize {
        self.routes.load().len()
    }
}

/// Receiving side of a node: merges every inbound edge, including ones added later.
pub struct Inbox<T> {
    wake: Arc<Notify>,
    added: mpsc::UnboundedReceiver<(EdgeId, EdgeRx<T>)>,
    added_closed: bool,
    edges: Vec<(EdgeId, EdgeRx<T>)>,
    next: usize,
}

impl<T> Inbox<T> {
    /// Waits for the next item from any inbound edge, round-robin by edge for fairness.
    /// Returns `None` when the node was removed or every inbound edge has closed for good.
    pub async fn recv(&mut self) -> Option<(EdgeId, T)> {
        loop {
            let wake = self.wake.clone();
            let notified = wake.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            loop {
                match self.added.try_recv() {
                    Ok(edge) => self.edges.push(edge),
                    Err(mpsc::error::TryRecvError::Empty) => break,
                    Err(mpsc::error::TryRecvError::Disconnected) => {
                        self.added_closed = true;
                        break;
                    }
                }
            }

            let n = self.edges.len();
            let mut closed = Vec::new();
            for i in 0..n {
                let idx = (self.next + i) % n;
                let (id, rx) = &mut self.edges[idx];
                match rx.try_recv() {
                    TryRecv::Item(item) => {
                        self.next = (idx + 1) % n.max(1);
                        return Some((*id, item));
                    }
                    TryRecv::Empty => {}
                    TryRecv::Closed => closed.push(*id),
                }
            }
            self.edges.retain(|(id, _)| !closed.contains(id));
            if self.edges.is_empty() && self.added_closed {
                return None;
            }
            notified.await;
        }
    }
}

/// Everything a node body receives.
pub struct NodeCtx<T> {
    pub id: NodeId,
    pub inbox: Inbox<T>,
    pub outbox: Outbox<T>,
    /// Cancelled when the node is removed or the graph shuts down.
    pub token: CancellationToken,
}

struct NodeEntry<T> {
    token: CancellationToken,
    routes: Routes<T>,
    wake: Arc<Notify>,
    added: mpsc::UnboundedSender<(EdgeId, EdgeRx<T>)>,
    join: Option<JoinHandle<()>>,
}

/// What removing a node dropped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoveReport {
    pub node: NodeId,
    pub edges: Vec<EdgeId>,
    /// Frames queued on the node's inbound edges when it was removed.
    pub dropped_frames: u64,
}

#[derive(Debug, thiserror::Error)]
pub enum GraphError {
    #[error(transparent)]
    Topology(#[from] TopologyError),
}

pub struct Graph<T> {
    topology: Topology,
    nodes: BTreeMap<NodeId, NodeEntry<T>>,
    edges: BTreeMap<EdgeId, EdgeHandle<T>>,
    session: CancellationToken,
    next_node: NodeId,
    next_edge: EdgeId,
}

impl<T: Clone + Send + 'static> Graph<T> {
    /// Creates a graph whose nodes are cancelled with `session`.
    pub fn new(session: CancellationToken) -> Self {
        Self {
            topology: Topology::new(),
            nodes: BTreeMap::new(),
            edges: BTreeMap::new(),
            session,
            next_node: 1,
            next_edge: 1,
        }
    }

    pub fn topology(&self) -> &Topology {
        &self.topology
    }

    fn register(&mut self, name: &str) -> (NodeId, NodeCtx<T>) {
        let id = self.next_node;
        self.next_node += 1;
        let token = self.session.child_token();
        let wake = Arc::new(Notify::new());
        let routes: Routes<T> = Arc::new(ArcSwap::from_pointee(Vec::new()));
        let (added_tx, added_rx) = mpsc::unbounded_channel();
        self.topology.add_node(id, name);
        self.nodes.insert(
            id,
            NodeEntry {
                token: token.clone(),
                routes: routes.clone(),
                wake: wake.clone(),
                added: added_tx,
                join: None,
            },
        );
        let ctx = NodeCtx {
            id,
            inbox: Inbox {
                wake,
                added: added_rx,
                added_closed: false,
                edges: Vec::new(),
                next: 0,
            },
            outbox: Outbox { routes },
            token,
        };
        (id, ctx)
    }

    /// Adds a node and spawns its body on the current tokio runtime.
    pub fn add_node<F, Fut>(&mut self, name: &str, body: F) -> NodeId
    where
        F: FnOnce(NodeCtx<T>) -> Fut,
        Fut: Future<Output = ()> + Send + 'static,
    {
        let (id, ctx) = self.register(name);
        let join = tokio::spawn(body(ctx));
        if let Some(entry) = self.nodes.get_mut(&id) {
            entry.join = Some(join);
        }
        id
    }

    /// Adds a node driven from outside the graph (for example transport ingress).
    /// The caller owns the returned context.
    pub fn add_external(&mut self, name: &str) -> NodeCtx<T> {
        self.register(name).1
    }

    /// Connects `from -> to`. A blocking edge that would close a blocking cycle is refused.
    pub fn connect(
        &mut self,
        from: NodeId,
        to: NodeId,
        policy: Policy,
        cap: usize,
    ) -> Result<EdgeId, GraphError> {
        let id = self.next_edge;
        self.topology.connect(
            id,
            EdgeSpec {
                from,
                to,
                policy,
                cap,
            },
        )?;
        self.next_edge += 1;
        let (to_wake, to_added) = {
            let entry = self.nodes.get(&to).ok_or(TopologyError::UnknownNode(to))?;
            (entry.wake.clone(), entry.added.clone())
        };
        let (tx, rx, handle) = edge(cap, policy, to_wake.clone());
        // The consumer learns about the edge first so no frame can arrive unseen.
        let _ = to_added.send((id, rx));
        to_wake.notify_waiters();
        to_wake.notify_one();
        if let Some(entry) = self.nodes.get(&from) {
            let route = Route { edge: id, tx };
            entry.routes.rcu(|current| {
                let mut next: Vec<Route<T>> = current.iter().cloned().collect();
                next.push(route.clone());
                next
            });
        }
        self.edges.insert(id, handle);
        Ok(id)
    }

    /// Connects a feedback edge. The policy must shed load; there is no default.
    pub fn feedback(
        &mut self,
        from: NodeId,
        to: NodeId,
        policy: FeedbackPolicy,
        cap: usize,
    ) -> Result<EdgeId, GraphError> {
        self.connect(from, to, policy.into(), cap)
    }

    /// Removes an edge. Returns how many queued frames it dropped.
    pub fn disconnect(&mut self, id: EdgeId) -> Result<u64, GraphError> {
        let spec = self.topology.disconnect(id)?;
        self.drop_route(spec.from, id);
        Ok(self.edges.remove(&id).map_or(0, |h| h.close()))
    }

    /// Removes a node mid-stream: cancels it and detaches its edges.
    ///
    /// Inbound edges are closed and their queued frames are counted as drops. Outbound edges
    /// only lose their sender, so downstream nodes still drain what was already sent.
    pub fn remove(&mut self, node: NodeId) -> Result<RemoveReport, GraphError> {
        let inbound: Vec<EdgeId> = self
            .topology
            .edges()
            .filter(|(_, e)| e.to == node)
            .map(|(id, _)| id)
            .collect();
        let incident = self.topology.remove_node(node)?;
        let entry = self.nodes.remove(&node);
        // Close inbound edges before cancelling the node. Otherwise the node can exit first on
        // another worker, and dropping its inbox would empty the queues before they are counted.
        let mut dropped_frames = 0;
        for eid in &incident {
            if let Some(handle) = self.edges.remove(eid)
                && inbound.contains(eid)
            {
                dropped_frames += handle.close();
            }
            let others: Vec<NodeId> = self.nodes.keys().copied().collect();
            for other in others {
                self.drop_route(other, *eid);
            }
        }
        if let Some(e) = &entry {
            e.token.cancel();
            e.routes.store(Arc::new(Vec::new()));
        }
        Ok(RemoveReport {
            node,
            edges: incident,
            dropped_frames,
        })
    }

    fn drop_route(&self, node: NodeId, edge: EdgeId) {
        if let Some(entry) = self.nodes.get(&node) {
            entry.routes.rcu(|current| {
                current
                    .iter()
                    .filter(|r| r.edge != edge)
                    .cloned()
                    .collect::<Vec<_>>()
            });
        }
    }

    pub fn edge_stats(&self, id: EdgeId) -> Option<&EdgeStats> {
        self.edges.get(&id).map(EdgeHandle::stats)
    }

    /// Queued frames on an edge.
    pub fn edge_len(&self, id: EdgeId) -> Option<usize> {
        self.edges.get(&id).map(EdgeHandle::len)
    }

    /// Cancels every node and waits for their tasks to finish.
    pub async fn shutdown(mut self) {
        self.session.cancel();
        let joins: Vec<JoinHandle<()>> = self
            .nodes
            .values_mut()
            .filter_map(|e| e.join.take())
            .collect();
        self.nodes.clear();
        for h in self.edges.values() {
            h.close();
        }
        for j in joins {
            let _ = j.await;
        }
    }
}
