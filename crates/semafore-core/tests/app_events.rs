use semafore_core::{
    reducer::*,
    task::{Lane, Survives},
};
use semafore_protocol::*;
use serde_json::json;
fn reducer(enabled: bool) -> SessionReducer {
    let mut c = SessionConfig::new("s");
    if enabled {
        c.features.push(FEATURE_APP_EVENTS.into());
    }
    let mut r = SessionReducer::new(c, 0);
    r.welcome(0);
    r
}
fn publish(data: serde_json::Value, task_id: Option<u64>, generation: Option<u64>) -> Event {
    Event::Publish {
        topic: "state.changed".into(),
        data,
        task_id,
        generation,
    }
}
fn frames(fx: Vec<Effect>) -> Vec<ServerFrame> {
    fx.into_iter()
        .filter_map(|f| {
            if let Effect::Send(f) = f {
                Some(f)
            } else {
                None
            }
        })
        .collect()
}
#[test]
fn publications_are_explicit_negotiated_bounded_and_do_not_consume_sequence_on_refusal() {
    let mut r = reducer(false);
    assert!(frames(r.handle(1, publish(json!(1), None, None))).is_empty());
    let mut r = reducer(true);
    let fx = frames(r.handle(
        1,
        Event::Commit {
            key: "private.secret".into(),
            value: json!("private"),
        },
    ));
    assert!(
        fx.iter()
            .all(|f| !matches!(f.body, ServerMessage::AppEvent(_)))
    );
    let first = frames(r.handle(2, publish(json!({"public":1}), None, None)))
        .pop()
        .unwrap();
    assert!(
        matches!(&first.body,ServerMessage::AppEvent(e) if e.context_version>0 && e.data==json!({"public":1}))
    );
    for topic in ["", "1bad", "has space", "é", &"a".repeat(65)] {
        assert!(
            frames(r.handle(
                3,
                Event::Publish {
                    topic: topic.into(),
                    data: json!(0),
                    task_id: None,
                    generation: None
                }
            ))
            .is_empty()
        );
    }
    // Valid JSON payload can still exceed the complete negotiated frame limit.
    assert!(valid_app_event(
        "a",
        &json!("x".repeat(MAX_APP_EVENT_BYTES - 2))
    ));
    assert!(
        frames(r.handle(
            4,
            publish(json!("x".repeat(MAX_APP_EVENT_BYTES - 2)), None, None)
        ))
        .is_empty()
    );
    assert!(!valid_app_event(
        "a",
        &json!("x".repeat(MAX_APP_EVENT_BYTES - 1))
    ));
    let second = frames(r.handle(5, publish(json!(2), None, None)))
        .pop()
        .unwrap();
    assert_eq!(second.server_seq, first.server_seq + 1);
    let replay = frames(r.handle(
        6,
        Event::Client {
            frame: ClientFrame {
                v: PROTOCOL_VERSION.into(),
                session_id: "s".into(),
                attachment_epoch: 1,
                command_window: Some("cw_1".into()),
                command_id: Some("replay".into()),
                body: ClientMessage::RuntimeReplay(RuntimeReplay {
                    after_server_seq: first.server_seq,
                }),
            },
        },
    ));
    assert_eq!(
        replay
            .iter()
            .find(|f| matches!(f.body, ServerMessage::AppEvent(_))),
        Some(&second)
    );
}
#[test]
fn task_publications_are_fenced_by_dependencies_deadline_and_cancellation() {
    for mode in ["dependency", "deadline", "cancel"] {
        let mut r = reducer(true);
        r.handle(
            1,
            Event::Commit {
                key: "input".into(),
                value: json!(1),
            },
        );
        r.handle(
            2,
            Event::SpawnTask {
                spec: TaskSpec {
                    name: "work".into(),
                    reads: vec!["input".into()],
                    lane: Lane::Background,
                    deadline_ms: Some(10),
                    survives: Survives::Interrupt,
                    args: json!(null),
                },
            },
        );
        let id = r.tasks().next().unwrap().id;
        assert_eq!(
            frames(r.handle(3, publish(json!("fresh"), Some(id), None)))
                .iter()
                .filter(|f| matches!(f.body, ServerMessage::AppEvent(_)))
                .count(),
            1
        );
        match mode {
            "dependency" => {
                r.handle(
                    4,
                    Event::Commit {
                        key: "input".into(),
                        value: json!(2),
                    },
                );
            }
            "cancel" => {
                r.handle(4, Event::Detach);
            }
            _ => {}
        }
        assert!(
            frames(r.handle(
                if mode == "deadline" { 13 } else { 5 },
                publish(json!("stale"), Some(id), None)
            ))
            .is_empty()
        );
        assert!(r.counters().fenced_results > 0);
    }
}
#[test]
fn generation_scoped_publication_is_rejected_after_detach_but_surviving_events_replay_on_new_attachment()
 {
    let mut r = reducer(true);
    let g = r.generation();
    r.handle(1, Event::Detach);
    assert!(frames(r.handle(2, publish(json!(0), None, Some(g)))).is_empty());
    let retained = frames(r.handle(3, publish(json!({"safe":true}), None, None)))
        .pop()
        .unwrap();
    r.handle(4, Event::Attach { epoch: 2 });
    let replay = frames(r.handle(
        5,
        Event::Client {
            frame: ClientFrame {
                v: PROTOCOL_VERSION.into(),
                session_id: "s".into(),
                attachment_epoch: 2,
                command_window: Some("cw_1".into()),
                command_id: Some("replay".into()),
                body: ClientMessage::RuntimeReplay(RuntimeReplay {
                    after_server_seq: retained.server_seq - 1,
                }),
            },
        },
    ));
    assert!(replay.iter().any(|f| f.server_seq == retained.server_seq
        && f.attachment_epoch == 2
        && f.body == retained.body));
}
