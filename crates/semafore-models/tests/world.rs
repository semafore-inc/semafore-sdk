//! The world-model adapter shape, pinned with the deterministic [`FakeWorld`].

use semafore_models::*;
use serde_json::json;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

async fn open(world: &FakeWorld) -> (WorldConnection, CancellationToken) {
    let cancel = CancellationToken::new();
    let setup = WorldSetup {
        prompt: Some("a quiet street".into()),
        ..WorldSetup::default()
    };
    (world.connect(setup, cancel.clone()).await.unwrap(), cancel)
}

async fn frame(conn: &mut WorldConnection) -> WorldFrame {
    match tokio::time::timeout(Duration::from_secs(5), conn.events.recv()).await {
        Ok(Some(WorldEvent::Frame(f))) => f,
        other => panic!("expected a frame, got {other:?}"),
    }
}

fn act(conn: &WorldConnection, seq: u64, dir: &str) {
    conn.actions.send_replace(Some(WorldAction {
        seq,
        value: json!({"move": dir}),
    }));
}

#[tokio::test(start_paused = true)]
async fn frames_come_at_the_model_rate_whether_or_not_anything_is_asked() {
    let world = FakeWorld::new(20);
    let (mut conn, _cancel) = open(&world).await;
    let start = tokio::time::Instant::now();
    let mut frames = Vec::new();
    for _ in 0..5 {
        frames.push(frame(&mut conn).await);
    }
    assert_eq!(
        frames.iter().map(|f| f.seq).collect::<Vec<_>>(),
        [1, 2, 3, 4, 5]
    );
    assert!(
        frames
            .iter()
            .all(|f| f.episode == 1 && f.action_seq.is_none())
    );
    assert_eq!(frames[4].pts_ms, 200);
    assert_eq!(start.elapsed(), Duration::from_millis(200));
    assert_eq!(world.setups()[0].prompt.as_deref(), Some("a quiet street"));
}

#[tokio::test(start_paused = true)]
async fn actions_are_latest_wins_and_frames_name_the_action_they_reflect() {
    let world = FakeWorld::new(10);
    let (mut conn, _cancel) = open(&world).await;
    frame(&mut conn).await;
    // Three actions between ticks: only the newest is ever seen.
    act(&conn, 1, "left");
    act(&conn, 2, "right");
    act(&conn, 3, "forward");
    let f = frame(&mut conn).await;
    assert_eq!(f.action_seq, Some(3));
    assert_eq!(&f.payload[..], &[1, 2, 3]);
    // With no new action, later frames still reflect the last one.
    assert_eq!(frame(&mut conn).await.action_seq, Some(3));
}

#[tokio::test(start_paused = true)]
async fn a_reset_fences_the_old_episode() {
    let world = FakeWorld::new(10);
    let (mut conn, _cancel) = open(&world).await;
    frame(&mut conn).await;
    frame(&mut conn).await;
    let setup = WorldSetup {
        prompt: Some("a beach".into()),
        seed: Some(7),
        ..WorldSetup::default()
    };
    conn.control
        .send(WorldControl::Reset { episode: 2, setup })
        .await
        .unwrap();
    let mut f = frame(&mut conn).await;
    // A frame already queued from episode 1 may still arrive first; none after episode 2.
    while f.episode == 1 {
        f = frame(&mut conn).await;
    }
    assert_eq!((f.episode, f.seq, f.pts_ms), (2, 1, 0));
    for _ in 0..3 {
        assert_eq!(frame(&mut conn).await.episode, 2);
    }
    assert_eq!(world.setups()[1].seed, Some(7));
}

#[tokio::test(start_paused = true)]
async fn pause_stops_frames_and_resume_continues_the_count() {
    let world = FakeWorld::new(10);
    let (mut conn, _cancel) = open(&world).await;
    assert_eq!(frame(&mut conn).await.seq, 1);
    conn.control.send(WorldControl::Pause).await.unwrap();
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert!(conn.events.try_recv().is_err(), "no frames while paused");
    conn.control.send(WorldControl::Resume).await.unwrap();
    assert_eq!(frame(&mut conn).await.seq, 2);
}

#[tokio::test(start_paused = true)]
async fn a_slow_consumer_loses_frames_visibly_and_never_slows_generation() {
    let mut world = FakeWorld::new(10);
    world.queue = 2;
    let (mut conn, _cancel) = open(&world).await;
    tokio::time::sleep(Duration::from_millis(1_050)).await;
    let a = frame(&mut conn).await;
    let b = frame(&mut conn).await;
    assert_eq!((a.seq, b.seq), (1, 2), "the queue kept the first two");
    // Generation kept its pace: the next frame is the 12th, not the 3rd.
    let c = frame(&mut conn).await;
    assert_eq!(c.seq, 12);
    assert_eq!(c.pts_ms, 1_100);
}

#[tokio::test(start_paused = true)]
async fn cancel_or_dropping_control_closes_the_world() {
    let world = FakeWorld::new(10);
    let (mut conn, cancel) = open(&world).await;
    frame(&mut conn).await;
    cancel.cancel();
    loop {
        match conn.events.recv().await {
            Some(WorldEvent::Frame(_)) => continue,
            Some(WorldEvent::Closed { reason }) => assert_eq!(reason, "cancelled"),
            None => {}
            Some(other) => panic!("unexpected {other:?}"),
        }
        break;
    }
    let (conn, _cancel) = open(&world).await;
    let WorldConnection {
        control,
        mut events,
        ..
    } = conn;
    drop(control);
    let mut last = None;
    while let Some(e) = events.recv().await {
        last = Some(e);
    }
    assert_eq!(
        last,
        Some(WorldEvent::Closed {
            reason: "control dropped".into()
        })
    );
}
