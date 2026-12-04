//! Bounded edges with explicit backpressure policies.
//!
//! Every edge is bounded and every drop is counted, so overload is always visible as a gap.
//! Only [`Policy::Block`] edges apply backpressure; a cycle in the graph must contain at least
//! one non-blocking edge (enforced by [`crate::topology`]).

use crate::sync::{Arc, AtomicU64, Mutex, MutexGuard, Ordering};
use std::collections::VecDeque;
use std::time::Duration;
use tokio::sync::Notify;
use tokio::time::Instant;

/// What a full edge does with a new item.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// Wait for space. Applies backpressure; never allowed to close a cycle.
    Block,
    /// Drop the oldest queued item.
    DropOldest,
    /// Keep only the newest item (coalescing).
    Latest,
    /// Accept at most one item per interval; drop the rest.
    Sample(Duration),
}

impl Policy {
    pub fn is_blocking(self) -> bool {
        matches!(self, Self::Block)
    }
}

/// Policies allowed on a feedback edge. There is deliberately no blocking variant and no
/// default: a feedback edge must say how it sheds load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeedbackPolicy {
    DropOldest,
    Latest,
    Sample(Duration),
}

impl From<FeedbackPolicy> for Policy {
    fn from(p: FeedbackPolicy) -> Self {
        match p {
            FeedbackPolicy::DropOldest => Policy::DropOldest,
            FeedbackPolicy::Latest => Policy::Latest,
            FeedbackPolicy::Sample(d) => Policy::Sample(d),
        }
    }
}

#[derive(Debug, Default)]
pub struct EdgeStats {
    pub accepted: AtomicU64,
    pub delivered: AtomicU64,
    pub dropped: AtomicU64,
}

impl EdgeStats {
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
    pub fn delivered(&self) -> u64 {
        self.delivered.load(Ordering::Relaxed)
    }
    pub fn accepted(&self) -> u64 {
        self.accepted.load(Ordering::Relaxed)
    }
}

struct State<T> {
    queue: VecDeque<T>,
    receiver_closed: bool,
    senders: usize,
    last_accept: Option<Instant>,
}

struct Shared<T> {
    state: Mutex<State<T>>,
    cap: usize,
    policy: Policy,
    /// Wakes the consumer. Shared by all inbound edges of one node.
    wake: std::sync::Arc<Notify>,
    space: Notify,
    stats: EdgeStats,
}

impl<T> Shared<T> {
    fn lock(&self) -> MutexGuard<'_, State<T>> {
        // A panic while holding this lock cannot leave the queue inconsistent.
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Outcome of a send that was not refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sent {
    Queued,
    /// Queued after dropping this many older items.
    QueuedDropping(u64),
    /// Dropped by the sampling policy.
    Sampled,
}

/// The receiver is gone; the item is returned.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
#[error("edge closed")]
pub struct Closed<T>(pub T);

pub struct EdgeTx<T> {
    shared: Arc<Shared<T>>,
}

pub struct EdgeRx<T> {
    shared: Arc<Shared<T>>,
}

/// Control handle kept by the graph to close an edge and read its stats.
pub struct EdgeHandle<T> {
    shared: Arc<Shared<T>>,
}

/// Creates a bounded edge. `wake` is notified whenever an item is queued or the edge closes.
pub fn edge<T>(
    cap: usize,
    policy: Policy,
    wake: std::sync::Arc<Notify>,
) -> (EdgeTx<T>, EdgeRx<T>, EdgeHandle<T>) {
    let cap = if matches!(policy, Policy::Latest) {
        1
    } else {
        cap.max(1)
    };
    let shared = Arc::new(Shared {
        state: Mutex::new(State {
            queue: VecDeque::new(),
            receiver_closed: false,
            senders: 1,
            last_accept: None,
        }),
        cap,
        policy,
        wake,
        space: Notify::new(),
        stats: EdgeStats::default(),
    });
    (
        EdgeTx {
            shared: shared.clone(),
        },
        EdgeRx {
            shared: shared.clone(),
        },
        EdgeHandle { shared },
    )
}

impl<T> EdgeTx<T> {
    /// Sends according to the edge policy. Only `Block` edges can wait.
    pub async fn send(&self, item: T) -> Result<Sent, Closed<T>> {
        let s = &self.shared;
        let mut item = Some(item);
        loop {
            let space = s.space.notified();
            tokio::pin!(space);
            space.as_mut().enable();
            {
                let mut st = s.lock();
                if st.receiver_closed {
                    return Err(Closed(item.take().expect("item present")));
                }
                let now = Instant::now();
                let outcome = match s.policy {
                    Policy::Sample(min) => {
                        if st.last_accept.is_some_and(|t| now.duration_since(t) < min) {
                            s.stats.dropped.fetch_add(1, Ordering::Relaxed);
                            return Ok(Sent::Sampled);
                        }
                        let dropped = if st.queue.len() >= s.cap {
                            st.queue.pop_front().map_or(0, |_| 1)
                        } else {
                            0
                        };
                        Some(dropped)
                    }
                    Policy::DropOldest | Policy::Latest => {
                        let mut dropped = 0;
                        while st.queue.len() >= s.cap {
                            st.queue.pop_front();
                            dropped += 1;
                        }
                        Some(dropped)
                    }
                    Policy::Block => (st.queue.len() < s.cap).then_some(0),
                };
                if let Some(dropped) = outcome {
                    st.queue.push_back(item.take().expect("item present"));
                    st.last_accept = Some(now);
                    drop(st);
                    s.stats.accepted.fetch_add(1, Ordering::Relaxed);
                    s.stats.dropped.fetch_add(dropped, Ordering::Relaxed);
                    s.wake.notify_waiters();
                    s.wake.notify_one();
                    return Ok(if dropped == 0 {
                        Sent::Queued
                    } else {
                        Sent::QueuedDropping(dropped)
                    });
                }
            }
            space.await;
        }
    }
}

impl<T> Clone for EdgeTx<T> {
    fn clone(&self) -> Self {
        self.shared.lock().senders += 1;
        Self {
            shared: self.shared.clone(),
        }
    }
}

impl<T> Drop for EdgeTx<T> {
    fn drop(&mut self) {
        let mut st = self.shared.lock();
        st.senders -= 1;
        let last = st.senders == 0;
        drop(st);
        if last {
            self.shared.wake.notify_waiters();
            self.shared.wake.notify_one();
        }
    }
}

/// Result of a non-blocking receive.
#[derive(Debug, PartialEq, Eq)]
pub enum TryRecv<T> {
    Item(T),
    Empty,
    /// No item and none can arrive.
    Closed,
}

impl<T> EdgeRx<T> {
    pub fn try_recv(&mut self) -> TryRecv<T> {
        let s = &self.shared;
        let mut st = s.lock();
        if let Some(item) = st.queue.pop_front() {
            drop(st);
            s.stats.delivered.fetch_add(1, Ordering::Relaxed);
            s.space.notify_waiters();
            return TryRecv::Item(item);
        }
        if st.senders == 0 || st.receiver_closed {
            TryRecv::Closed
        } else {
            TryRecv::Empty
        }
    }

    /// Waits for the next item. Returns `None` once the edge is closed and drained.
    pub async fn recv(&mut self) -> Option<T> {
        loop {
            let wake = self.shared.wake.clone();
            let notified = wake.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            match self.try_recv() {
                TryRecv::Item(item) => return Some(item),
                TryRecv::Closed => return None,
                TryRecv::Empty => notified.await,
            }
        }
    }

    pub fn stats(&self) -> &EdgeStats {
        &self.shared.stats
    }
}

impl<T> Drop for EdgeRx<T> {
    fn drop(&mut self) {
        close(&self.shared);
    }
}

fn close<T>(s: &Shared<T>) -> u64 {
    let mut st = s.lock();
    st.receiver_closed = true;
    let pending = st.queue.len() as u64;
    st.queue.clear();
    drop(st);
    s.stats.dropped.fetch_add(pending, Ordering::Relaxed);
    s.space.notify_waiters();
    s.wake.notify_waiters();
    pending
}

impl<T> EdgeHandle<T> {
    /// Closes the edge from the consumer side. Queued items are dropped and counted;
    /// returns how many were dropped by this close.
    pub fn close(&self) -> u64 {
        close(&self.shared)
    }

    pub fn stats(&self) -> &EdgeStats {
        &self.shared.stats
    }

    pub fn policy(&self) -> Policy {
        self.shared.policy
    }

    pub fn len(&self) -> usize {
        self.shared.lock().queue.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn capacity(&self) -> usize {
        self.shared.cap
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn new<T>(cap: usize, policy: Policy) -> (EdgeTx<T>, EdgeRx<T>, EdgeHandle<T>) {
        edge(cap, policy, std::sync::Arc::new(Notify::new()))
    }

    #[tokio::test(start_paused = true)]
    async fn block_applies_backpressure() {
        let (tx, mut rx, h) = new::<u32>(2, Policy::Block);
        tx.send(1).await.unwrap();
        tx.send(2).await.unwrap();
        let send3 = tokio::spawn(async move { tx.send(3).await });
        tokio::time::sleep(Duration::from_millis(10)).await;
        assert!(!send3.is_finished(), "third send must wait for space");
        assert_eq!(rx.recv().await, Some(1));
        assert_eq!(send3.await.unwrap(), Ok(Sent::Queued));
        assert_eq!(h.len(), 2);
        assert_eq!(h.stats().dropped(), 0);
    }

    #[tokio::test]
    async fn drop_oldest_counts_drops() {
        let (tx, mut rx, h) = new::<u32>(2, Policy::DropOldest);
        for i in 0..5 {
            tx.send(i).await.unwrap();
        }
        assert_eq!(h.stats().dropped(), 3);
        assert_eq!(rx.recv().await, Some(3));
        assert_eq!(rx.recv().await, Some(4));
    }

    #[tokio::test]
    async fn latest_keeps_only_newest() {
        let (tx, mut rx, h) = new::<u32>(8, Policy::Latest);
        for i in 0..4 {
            tx.send(i).await.unwrap();
        }
        assert_eq!(h.capacity(), 1);
        assert_eq!(h.stats().dropped(), 3);
        drop(tx);
        assert_eq!(rx.recv().await, Some(3));
        assert_eq!(rx.recv().await, None);
    }

    #[tokio::test(start_paused = true)]
    async fn sample_limits_rate() {
        let (tx, _rx, h) = new::<u32>(4, Policy::Sample(Duration::from_secs(1)));
        assert_eq!(tx.send(0).await, Ok(Sent::Queued));
        assert_eq!(tx.send(1).await, Ok(Sent::Sampled));
        tokio::time::advance(Duration::from_millis(1001)).await;
        assert_eq!(tx.send(2).await, Ok(Sent::Queued));
        assert_eq!(h.stats().dropped(), 1);
        assert_eq!(h.len(), 2);
    }

    #[tokio::test]
    async fn close_counts_pending_and_refuses_senders() {
        let (tx, _rx, h) = new::<u32>(4, Policy::Block);
        tx.send(1).await.unwrap();
        tx.send(2).await.unwrap();
        assert_eq!(h.close(), 2);
        assert_eq!(tx.send(3).await, Err(Closed(3)));
        assert_eq!(h.stats().dropped(), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn close_wakes_blocked_sender() {
        let (tx, _rx, h) = new::<u32>(1, Policy::Block);
        tx.send(1).await.unwrap();
        let blocked = tokio::spawn(async move { tx.send(2).await });
        tokio::time::sleep(Duration::from_millis(5)).await;
        h.close();
        assert_eq!(blocked.await.unwrap(), Err(Closed(2)));
    }
}
