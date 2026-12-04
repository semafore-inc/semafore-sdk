use semafore_core::edge::{FeedbackPolicy, Policy};
use semafore_core::graph::{Graph, GraphError};
use semafore_core::topology::TopologyError;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;

/// A frame that can travel around a feedback loop a bounded number of times.
#[derive(Clone, Debug)]
struct Msg {
    #[allow(dead_code)] // carried for debugging output
    id: u64,
    hops: u32,
}

/// Forwards everything it receives, adding one hop.
fn relay(graph: &mut Graph<Msg>, name: &str, seen: Arc<AtomicU64>) -> u64 {
    graph.add_node(name, move |mut ctx| async move {
        loop {
            tokio::select! {
                _ = ctx.token.cancelled() => break,
                item = ctx.inbox.recv() => {
                    let Some((_, mut m)) = item else { break };
                    seen.fetch_add(1, Ordering::Relaxed);
                    m.hops += 1;
                    ctx.outbox.send(m).await;
                }
            }
        }
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn blocking_cycle_is_refused_at_runtime() {
    let mut g = Graph::<Msg>::new(CancellationToken::new());
    let a = relay(&mut g, "a", Arc::default());
    let b = relay(&mut g, "b", Arc::default());
    g.connect(a, b, Policy::Block, 4).unwrap();
    let err = g.connect(b, a, Policy::Block, 4).unwrap_err();
    assert!(matches!(
        err,
        GraphError::Topology(TopologyError::BlockingCycle { .. })
    ));
    g.feedback(b, a, FeedbackPolicy::Latest, 1).unwrap();
    assert!(g.topology().blocking_edges_are_acyclic());
    g.shutdown().await;
}

/// source -> planner -(block)-> critic -(block)-> sink, critic -(latest feedback)-> planner.
/// The critic's verdict loops back into the planner while new frames keep arriving. A slow
/// sink applies backpressure through blocking edges, yet the loop cannot deadlock.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn feedback_loop_under_load_does_not_deadlock() {
    let mut g = Graph::<Msg>::new(CancellationToken::new());
    let planner_seen = Arc::new(AtomicU64::new(0));
    let planner = relay(&mut g, "planner", planner_seen.clone());

    // Critic forwards to the sink and, while a frame still has hop budget, back to the planner.
    let critic = g.add_node("critic", |mut ctx| async move {
        while let Some((_, m)) = ctx.inbox.recv().await {
            ctx.outbox.send(m).await;
        }
    });
    let sink_count = Arc::new(AtomicU64::new(0));
    let sc = sink_count.clone();
    let sink = g.add_node("sink", move |mut ctx| async move {
        while let Some((_, _m)) = ctx.inbox.recv().await {
            tokio::time::sleep(Duration::from_micros(50)).await;
            sc.fetch_add(1, Ordering::Relaxed);
        }
    });

    let src = g.add_external("source");
    g.connect(src.id, planner, Policy::Block, 8).unwrap();
    g.connect(planner, critic, Policy::Block, 2).unwrap();
    g.connect(critic, sink, Policy::Block, 2).unwrap();
    let fb = g
        .feedback(critic, planner, FeedbackPolicy::Latest, 1)
        .unwrap();

    let sent = 2_000u64;
    let done = timeout(Duration::from_secs(20), async {
        for id in 0..sent {
            src.outbox.send(Msg { id, hops: 0 }).await;
        }
    })
    .await;
    assert!(done.is_ok(), "producer deadlocked");

    // Everything from the source plus the feedback that was kept reaches the planner.
    let settled = timeout(Duration::from_secs(20), async {
        while sink_count.load(Ordering::Relaxed) < sent {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await;
    assert!(
        settled.is_ok(),
        "pipeline stalled: sink saw {}",
        sink_count.load(Ordering::Relaxed)
    );
    let stats = g.edge_stats(fb).unwrap();
    assert!(stats.accepted() > 0, "feedback edge carried traffic");
    assert!(
        stats.dropped() > 0,
        "feedback edge shed load instead of blocking"
    );
    assert!(planner_seen.load(Ordering::Relaxed) >= sent);
    drop(src);
    g.shutdown().await;
}

/// Nodes can be added and removed while frames flow; removal reports queued frames.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn topology_changes_while_streaming() {
    let mut g = Graph::<Msg>::new(CancellationToken::new());
    let src = g.add_external("camera");

    // A stuck consumer: never reads, so its inbound queue fills.
    let stuck = g.add_node("stuck", |ctx| async move {
        // Own the whole context: dropping the inbox would close its edges.
        let ctx = ctx;
        ctx.token.cancelled().await;
    });
    let to_stuck = g.connect(src.id, stuck, Policy::DropOldest, 3).unwrap();

    for id in 0..10 {
        src.outbox.send(Msg { id, hops: 0 }).await;
    }
    assert_eq!(g.edge_len(to_stuck), Some(3));
    assert_eq!(g.edge_stats(to_stuck).unwrap().dropped(), 7);

    // Add a live consumer mid-stream; it sees only frames sent after it joined.
    let live_count = Arc::new(AtomicU64::new(0));
    let lc = live_count.clone();
    let live = g.add_node("detector", move |mut ctx| async move {
        while let Some(_m) = ctx.inbox.recv().await {
            lc.fetch_add(1, Ordering::Relaxed);
        }
    });
    let v_before = g.topology().version();
    g.connect(src.id, live, Policy::Block, 4).unwrap();
    assert!(g.topology().version() > v_before);
    assert_eq!(src.outbox.fan_out(), 2);

    let report = g.remove(stuck).unwrap();
    assert_eq!(
        report.dropped_frames, 3,
        "queued frames are reported, not lost silently"
    );
    assert_eq!(src.outbox.fan_out(), 1);

    for id in 10..30 {
        src.outbox.send(Msg { id, hops: 0 }).await;
    }
    timeout(Duration::from_secs(5), async {
        while live_count.load(Ordering::Relaxed) < 20 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("live consumer received the new frames");

    // Removing the source closes the detector's input; it exits on its own.
    drop(src);
    g.shutdown().await;
}

/// Spawning and cancelling many short-lived nodes leaves no stuck tasks.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn dynamic_spawn_and_cancel() {
    let session = CancellationToken::new();
    let mut g = Graph::<Msg>::new(session.clone());
    let src = g.add_external("events");
    let mut nodes = Vec::new();
    for i in 0..50 {
        let n = relay(&mut g, &format!("task{i}"), Arc::default());
        g.connect(src.id, n, Policy::Latest, 1).unwrap();
        nodes.push(n);
        src.outbox.send(Msg { id: i, hops: 0 }).await;
        if i % 2 == 0 {
            g.remove(n).unwrap();
        }
    }
    assert_eq!(src.outbox.fan_out(), 25);
    timeout(Duration::from_secs(5), g.shutdown())
        .await
        .expect("all nodes stop on cancel");
    assert!(session.is_cancelled());
}
