//! Replay of retained events and resident detach/reattach (Plan 29 D2, ADR-077).

use semafore_core::reducer::*;
use semafore_core::task::{Lane, Survives};
use semafore_protocol::*;
use serde_json::Value;

fn reducer(replay_events: usize) -> SessionReducer {
    let mut cfg = SessionConfig::new("sess_1");
    cfg.replay_events = replay_events;
    let mut r = SessionReducer::new(cfg, 0);
    r.welcome(0);
    r
}

fn frame(epoch: u64, command_id: Option<&str>, body: ClientMessage) -> Event {
    Event::Client {
        frame: ClientFrame {
            v: PROTOCOL_VERSION.into(),
            session_id: "sess_1".into(),
            attachment_epoch: epoch,
            command_window: command_id.map(|_| "cw_1".into()),
            command_id: command_id.map(str::to_owned),
            body,
        },
    }
}

fn say(epoch: u64, seq: u64, s: &str) -> Event {
    frame(
        epoch,
        None,
        ClientMessage::ObservationSubmit(ObservationSubmit {
            track_id: "user".into(),
            track_seq: seq,
            captured_at: seq,
            data: ObservationData::Text { text: s.into() },
        }),
    )
}

fn replay(epoch: u64, after: u64) -> Event {
    frame(
        epoch,
        Some("rp"),
        ClientMessage::RuntimeReplay(RuntimeReplay {
            after_server_seq: after,
        }),
    )
}

fn frames(effects: &[Effect]) -> Vec<ServerFrame> {
    effects
        .iter()
        .filter_map(|e| match e {
            Effect::Send(f) => Some(f.clone()),
            _ => None,
        })
        .collect()
}

fn spawn(name: &str, survives: Survives) -> Event {
    Event::SpawnTask {
        spec: TaskSpec {
            name: name.into(),
            reads: vec![],
            lane: Lane::Background,
            deadline_ms: None,
            survives,
            args: Value::Null,
        },
    }
}

/// The result of the newest `command.ack` (replay can return older ones first).
fn ack_result(fs: &[ServerFrame]) -> Value {
    fs.iter()
        .rev()
        .find_map(|f| match &f.body {
            ServerMessage::CommandAck(a) => Some(a.result.clone()),
            _ => None,
        })
        .expect("command.ack")
}

/// A turn whose output streams two chunks; returns the frames it sent.
fn turn(r: &mut SessionReducer, epoch: u64, seq: u64) -> Vec<ServerFrame> {
    let mut out = frames(&r.handle(1, say(epoch, seq, "hi")));
    let (id, generation) = out
        .iter()
        .find_map(|f| match &f.body {
            ServerMessage::OutputDelta(d) => Some((d.output_id.clone(), d.generation)),
            _ => None,
        })
        .unwrap_or_else(|| (format!("out_{seq}"), r.generation()));
    for text in ["a", "b"] {
        out.extend(frames(&r.handle(
            2,
            Event::OutputChunk {
                output_id: id.clone(),
                generation,
                text: text.into(),
            },
        )));
    }
    out
}

#[test]
fn replay_returns_exactly_the_missed_events_with_their_sequence_numbers() {
    let mut r = reducer(64);
    let first = turn(&mut r, 1, 1);
    let cursor = first.first().unwrap().server_seq - 1;
    let fx = frames(&r.handle(3, replay(1, cursor)));
    let replayed: Vec<_> = fx
        .iter()
        .filter(|f| !matches!(f.body, ServerMessage::CommandAck(_)))
        .cloned()
        .collect();
    assert_eq!(replayed, first, "same frames, same server_seq, same order");
    let result = ack_result(&fx);
    assert_eq!(result["status"], "replayed");
    assert_eq!(result["count"], first.len());
    // Nothing missed: an up-to-date cursor replays nothing.
    let latest = fx.last().unwrap().server_seq;
    let fx = frames(&r.handle(
        4,
        frame(
            1,
            Some("rp2"),
            ClientMessage::RuntimeReplay(RuntimeReplay {
                after_server_seq: latest,
            }),
        ),
    ));
    assert_eq!(ack_result(&fx)["count"], 0);
}

#[test]
fn an_evicted_or_future_cursor_gets_a_gap_and_a_snapshot_to_resume_from() {
    let mut r = reducer(2);
    turn(&mut r, 1, 1);
    turn(&mut r, 1, 2);
    for (cmd, cursor) in [("old", 0), ("ahead", 10_000)] {
        let fx = frames(&r.handle(
            5,
            frame(
                1,
                Some(cmd),
                ClientMessage::RuntimeReplay(RuntimeReplay {
                    after_server_seq: cursor,
                }),
            ),
        ));
        let ServerMessage::RuntimeError(err) = &fx[0].body else {
            panic!("expected runtime.error, got {:?}", fx[0].body)
        };
        assert_eq!(err.code, ErrorCode::ReplayUnavailable);
        let ServerMessage::RuntimeSnapshot(snap) = &fx[1].body else {
            panic!("expected snapshot")
        };
        // The snapshot covers everything through itself: it is the client's new cursor.
        assert_eq!(snap.through_server_seq, fx[1].server_seq);
        assert_eq!(ack_result(&fx)["status"], "replay_unavailable");
    }
    let before = r.server_seq();
    let fx = frames(&r.handle(
        6,
        frame(
            1,
            Some("ok"),
            ClientMessage::RuntimeReplay(RuntimeReplay {
                after_server_seq: before - 1,
            }),
        ),
    ));
    assert_eq!(ack_result(&fx)["status"], "replayed");
}

#[test]
fn detach_invalidates_output_and_keeps_only_tasks_that_survive_detach() {
    let mut r = reducer(64);
    turn(&mut r, 1, 1);
    r.handle(2, spawn("turn", Survives::Turn));
    r.handle(2, spawn("interrupt", Survives::Interrupt));
    r.handle(2, spawn("detach", Survives::Detach));
    let generation = r.generation();
    let fx = r.handle(3, Event::Detach);
    assert!(r.is_detached());
    assert!(fx.contains(&Effect::CancelGeneration { generation }));
    let fs = frames(&fx);
    assert!(fs.iter().any(|f| matches!(
        &f.body,
        ServerMessage::OutputInvalidated(i) if i.reason == InvalidationReason::Detached
    )));
    let cancelled: Vec<_> = r
        .tasks()
        .filter(|t| t.state == TaskState::Cancelled)
        .map(|t| t.name.clone())
        .collect();
    assert_eq!(cancelled, vec!["turn", "interrupt"]);
    let alive: Vec<_> = r
        .tasks()
        .filter(|t| matches!(t.state, TaskState::Queued | TaskState::Running))
        .map(|t| t.name.clone())
        .collect();
    assert_eq!(alive, vec!["detach"]);
    // A second detach changes nothing.
    assert!(frames(&r.handle(4, Event::Detach)).is_empty());
    // A frame still queued from the lost transport is refused, not turned into a turn.
    let late = frames(&r.handle(5, say(1, 2, "late")));
    assert!(
        matches!(&late[0].body, ServerMessage::RuntimeError(e) if e.code == ErrorCode::StaleAttachment)
    );
    assert_eq!(late.len(), 1);
}

#[test]
fn reattach_advances_the_epoch_fences_the_old_one_and_replays_what_was_missed() {
    let mut r = reducer(64);
    let seen = frames(&r.handle(
        1,
        frame(
            1,
            Some("c1"),
            ClientMessage::InteractionInterrupt(InteractionInterrupt { generation: 0 }),
        ),
    ));
    let cursor = seen.last().unwrap().server_seq;
    r.handle(2, spawn("watch", Survives::Detach));
    r.handle(3, Event::Detach);
    // While detached, work that survives keeps producing reliable events.
    let task = r.tasks().next().unwrap().id;
    r.handle(
        4,
        Event::TaskFinished {
            task_id: task,
            outcome: TaskOutcome::Done,
        },
    );

    let fx = frames(&r.handle(5, Event::Attach { epoch: 2 }));
    assert!(!r.is_detached());
    assert_eq!(fx.len(), 1);
    assert!(matches!(fx[0].body, ServerMessage::RuntimeWelcome(_)));
    assert_eq!(fx[0].attachment_epoch, 2);

    // The old attachment is fenced; a stale or equal epoch cannot take over again.
    let stale = frames(&r.handle(6, say(1, 1, "late")));
    assert!(
        matches!(&stale[0].body, ServerMessage::RuntimeError(e) if e.code == ErrorCode::StaleAttachment)
    );
    let again = frames(&r.handle(6, Event::Attach { epoch: 2 }));
    assert!(
        matches!(&again[0].body, ServerMessage::RuntimeError(e) if e.code == ErrorCode::StaleAttachment)
    );

    // Replay from the cursor the client last applied returns everything since, stamped with
    // the new epoch, never the welcome.
    let latest = r.server_seq();
    let fx = frames(&r.handle(7, replay(2, cursor)));
    let replayed: Vec<_> = fx
        .iter()
        .filter(|f| !matches!(f.body, ServerMessage::CommandAck(_)))
        .collect();
    assert!(!replayed.is_empty());
    assert!(replayed.iter().all(|f| f.attachment_epoch == 2));
    assert!(
        replayed
            .iter()
            .all(|f| f.server_seq > cursor && f.server_seq <= latest)
    );
    assert!(
        replayed
            .iter()
            .all(|f| !matches!(f.body, ServerMessage::RuntimeWelcome(_)))
    );
    assert!(
        replayed
            .iter()
            .any(|f| matches!(f.body, ServerMessage::TaskStatus(_)))
    );
    assert!(replayed.iter().any(|f| matches!(
        &f.body,
        ServerMessage::OutputInvalidated(i) if i.reason == InvalidationReason::Detached
    )));

    // A command repeated after reattach returns its original outcome (one dedupe window).
    let dup = frames(&r.handle(
        8,
        frame(
            2,
            Some("c1"),
            ClientMessage::InteractionInterrupt(InteractionInterrupt { generation: 0 }),
        ),
    ));
    assert_eq!(ack_result(&dup), ack_result(&seen));
}

#[test]
fn retention_is_bounded() {
    let mut r = reducer(3);
    for i in 1..=10 {
        turn(&mut r, 1, i);
    }
    let fx = frames(&r.handle(9, replay(1, r.server_seq() - 3)));
    assert_eq!(ack_result(&fx)["count"], 3);
}
