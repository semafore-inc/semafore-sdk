use proptest::prelude::*;
use semafore_core::reducer::*;
use semafore_core::task::{Lane, Survives};
use semafore_core::testing::InvariantChecker;
use semafore_protocol::*;
use serde_json::json;

fn reducer() -> SessionReducer {
    let mut r = SessionReducer::new(SessionConfig::new("sess_1"), 0);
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

fn text(seq: u64, s: &str) -> Event {
    frame(
        1,
        None,
        ClientMessage::ObservationSubmit(ObservationSubmit {
            track_id: "user".into(),
            track_seq: seq,
            captured_at: seq,
            data: ObservationData::Text { text: s.into() },
        }),
    )
}

fn scene(seq: u64, object: &str) -> Event {
    frame(
        1,
        None,
        ClientMessage::ObservationSubmit(ObservationSubmit {
            track_id: "camera".into(),
            track_seq: seq,
            captured_at: seq,
            data: ObservationData::Json {
                value: json!({"object": object}),
            },
        }),
    )
}

fn interrupt(cmd: &str, generation: u64) -> Event {
    frame(
        1,
        Some(cmd),
        ClientMessage::InteractionInterrupt(InteractionInterrupt { generation }),
    )
}

fn sent(effects: &[Effect]) -> Vec<ServerMessage> {
    effects
        .iter()
        .filter_map(|e| match e {
            Effect::Send(f) => Some(f.body.clone()),
            _ => None,
        })
        .collect()
}

fn types(effects: &[Effect]) -> Vec<&'static str> {
    effects
        .iter()
        .filter_map(|e| match e {
            Effect::Send(f) => Some(f.body.type_name()),
            _ => None,
        })
        .collect()
}

fn respond(effects: &[Effect]) -> (String, u64) {
    effects
        .iter()
        .find_map(|e| match e {
            Effect::Respond {
                output_id,
                generation,
                ..
            } => Some((output_id.clone(), *generation)),
            _ => None,
        })
        .expect("respond effect")
}

fn started(effects: &[Effect]) -> Vec<u64> {
    effects
        .iter()
        .filter_map(|e| match e {
            Effect::StartTask { task_id, .. } => Some(*task_id),
            _ => None,
        })
        .collect()
}

fn chunk(output_id: &str, generation: u64, t: &str) -> Event {
    Event::OutputChunk {
        output_id: output_id.into(),
        generation,
        text: t.into(),
    }
}

fn spawn(name: &str, reads: &[&str], survives: Survives) -> Event {
    Event::SpawnTask {
        spec: TaskSpec {
            name: name.into(),
            reads: reads.iter().map(|s| s.to_string()).collect(),
            lane: Lane::Background,
            deadline_ms: None,
            survives,
            args: serde_json::Value::Null,
        },
    }
}

#[test]
fn interrupt_during_active_output_fences_stale_chunks() {
    let mut r = reducer();
    let (out, generation) = respond(&r.handle(1, text(1, "what is this?")));
    assert_eq!(
        types(&r.handle(2, chunk(&out, generation, "It is"))),
        vec!["output.delta"]
    );

    let fx = r.handle(3, interrupt("cmd_1", generation));
    assert_eq!(types(&fx), vec!["output.invalidated", "command.ack"]);
    let ServerMessage::OutputInvalidated(inv) = &sent(&fx)[0] else {
        unreachable!()
    };
    assert_eq!(
        (inv.generation, inv.next_generation, inv.last_sent_chunk_seq),
        (1, 2, Some(1))
    );
    assert!(fx.contains(&Effect::CancelGeneration { generation: 1 }));

    // The model keeps streaming for a while; nothing reaches the client.
    assert!(sent(&r.handle(4, chunk(&out, generation, " a cup"))).is_empty());
    assert!(
        sent(&r.handle(
            5,
            Event::OutputDone {
                output_id: out,
                generation
            }
        ))
        .is_empty()
    );
    assert_eq!(r.counters().fenced_chunks, 2);
}

#[test]
fn new_turn_supersedes_active_output() {
    let mut r = reducer();
    let (out1, g1) = respond(&r.handle(1, text(1, "first")));
    r.handle(2, chunk(&out1, g1, "a"));
    let fx = r.handle(3, text(2, "actually, second"));
    assert_eq!(types(&fx), vec!["output.invalidated"]);
    let (out2, g2) = respond(&fx);
    assert_eq!(g2, g1 + 1);
    assert!(sent(&r.handle(4, chunk(&out1, g1, "stale"))).is_empty());
    assert_eq!(
        types(&r.handle(5, chunk(&out2, g2, "fresh"))),
        vec!["output.delta"]
    );
    assert_eq!(
        types(&r.handle(
            6,
            Event::OutputDone {
                output_id: out2,
                generation: g2
            }
        )),
        vec!["output.completed"]
    );
}

#[test]
fn slow_result_crosses_generations_only_with_current_deps() {
    let mut r = reducer();
    r.handle(1, scene(1, "cup"));
    r.handle(2, text(1, "what am I holding?"));
    let fx = r.handle(3, spawn("identify", &["obs.camera"], Survives::Interrupt));
    let task = started(&fx)[0];
    // User interrupts and asks again; the scene is unchanged.
    let g = r.generation();
    r.handle(4, interrupt("cmd_1", g));
    let fx = r.handle(
        5,
        Event::TaskFinished {
            task_id: task,
            outcome: TaskOutcome::Commit {
                key: "scene.identified".into(),
                value: json!("a cup"),
            },
        },
    );
    let ServerMessage::TaskStatus(s) = &sent(&fx)[0] else {
        panic!("{fx:?}")
    };
    assert_eq!(s.state, TaskState::Accepted);
    assert_eq!(r.context().version_of("scene.identified"), 1);

    // Second task reads the scene, which then changes: its result is fenced.
    let fx = r.handle(6, spawn("identify", &["obs.camera"], Survives::Interrupt));
    let task2 = started(&fx)[0];
    let fx = r.handle(7, scene(2, "bowl"));
    let statuses: Vec<_> = sent(&fx)
        .into_iter()
        .filter_map(|m| match m {
            ServerMessage::TaskStatus(s) => Some(s),
            _ => None,
        })
        .collect();
    assert_eq!(statuses[0].state, TaskState::Obsolete);
    assert!(fx.contains(&Effect::CancelTask { task_id: task2 }));
    let fx = r.handle(
        8,
        Event::TaskFinished {
            task_id: task2,
            outcome: TaskOutcome::Commit {
                key: "scene.identified".into(),
                value: json!("a cup"),
            },
        },
    );
    assert!(
        sent(&fx).is_empty(),
        "late result of obsolete task is fenced"
    );
    assert_eq!(
        r.context().get("scene.identified").unwrap().value,
        json!("a cup")
    );
    assert_eq!(r.context().version_of("scene.identified"), 1);
}

#[test]
fn turn_scoped_task_is_cancelled_by_interrupt_but_surviving_task_is_not() {
    let mut cfg = SessionConfig::new("sess_1");
    cfg.limits.max_background_tasks = 2;
    let mut r = SessionReducer::new(cfg, 0);
    r.welcome(0);
    r.handle(1, text(1, "hi"));
    assert_eq!(
        started(&r.handle(2, spawn("quick", &[], Survives::Turn))),
        vec![1]
    );
    assert_eq!(
        started(&r.handle(3, spawn("deep", &[], Survives::Interrupt))),
        vec![2]
    );
    let fx = r.handle(4, interrupt("cmd_1", r.generation()));
    assert!(fx.contains(&Effect::CancelTask { task_id: 1 }));
    assert!(!fx.contains(&Effect::CancelTask { task_id: 2 }));
    assert_eq!(r.task(1).unwrap().state, TaskState::Cancelled);
    assert_eq!(r.task(2).unwrap().state, TaskState::Running);
}

#[test]
fn background_concurrency_is_bounded() {
    let mut r = reducer(); // max_background_tasks = 1
    assert_eq!(
        started(&r.handle(1, spawn("a", &[], Survives::Interrupt))),
        vec![1]
    );
    assert!(started(&r.handle(2, spawn("b", &[], Survives::Interrupt))).is_empty());
    assert_eq!(r.task(2).unwrap().state, TaskState::Queued);
    let fx = r.handle(
        3,
        Event::TaskFinished {
            task_id: 1,
            outcome: TaskOutcome::Done,
        },
    );
    assert_eq!(started(&fx), vec![2]);
}

#[test]
fn deadline_expires_running_and_queued_tasks() {
    let mut r = reducer();
    let spec = |name: &str| Event::SpawnTask {
        spec: TaskSpec {
            name: name.into(),
            reads: vec![],
            lane: Lane::Background,
            deadline_ms: Some(100),
            survives: Survives::Interrupt,
            args: serde_json::Value::Null,
        },
    };
    r.handle(0, spec("a"));
    r.handle(0, spec("b"));
    r.handle(101, Event::Tick);
    assert_eq!(r.task(1).unwrap().state, TaskState::Expired);
    assert_eq!(r.task(2).unwrap().state, TaskState::Cancelled);
    assert_eq!(r.task(2).unwrap().reason.as_deref(), Some("deadline"));
}

#[test]
fn duplicate_command_returns_original_outcome_without_repeating_work() {
    let mut r = reducer();
    r.handle(1, text(1, "hi"));
    let g = r.generation();
    let first = r.handle(2, interrupt("cmd_1", g));
    assert_eq!(types(&first), vec!["output.invalidated", "command.ack"]);
    let again = r.handle(3, interrupt("cmd_1", g));
    assert_eq!(types(&again), vec!["command.ack"]);
    let ServerMessage::CommandAck(ack) = &sent(&again)[0] else {
        unreachable!()
    };
    assert!(ack.duplicate);
    assert_eq!(
        ack.result,
        json!({"status": "applied", "generation": g + 1})
    );
    assert_eq!(
        r.generation(),
        g + 1,
        "duplicate did not advance the generation again"
    );

    let changed = r.handle(4, interrupt("cmd_1", g + 5));
    let ServerMessage::RuntimeError(err) = &sent(&changed)[0] else {
        unreachable!()
    };
    assert_eq!(err.code, ErrorCode::CommandConflict);
}

#[test]
fn stale_attachment_is_refused_before_dedupe() {
    let mut r = reducer();
    r.handle(1, text(1, "hi"));
    let g = r.generation();
    r.handle(2, interrupt("cmd_1", g));
    // Same command ID from an older attachment: refused as stale, not served as a duplicate.
    let stale = frame(
        0,
        Some("cmd_1"),
        ClientMessage::InteractionInterrupt(InteractionInterrupt { generation: g }),
    );
    let fx = r.handle(3, stale);
    let ServerMessage::RuntimeError(err) = &sent(&fx)[0] else {
        unreachable!()
    };
    assert_eq!(err.code, ErrorCode::StaleAttachment);
    assert_eq!(err.retry, RetryScope::AfterReattach);
    assert_eq!(r.counters().duplicate_commands, 0);
}

#[test]
fn expired_command_window_requires_status_read() {
    let mut cfg = SessionConfig::new("sess_1");
    cfg.command_window_ttl_ms = 100;
    let mut r = SessionReducer::new(cfg, 0);
    let fx = r.handle(100, interrupt("cmd_1", 0));
    let ServerMessage::RuntimeError(err) = &sent(&fx)[0] else {
        unreachable!()
    };
    assert_eq!(
        (err.code, err.retry),
        (ErrorCode::CommandExpired, RetryScope::ReadStatus)
    );
}

#[test]
fn observation_gap_and_duplicate_are_explicit() {
    let mut r = reducer();
    r.handle(1, scene(1, "cup"));
    let fx = r.handle(2, scene(4, "cup"));
    let ServerMessage::ObservationGap(gap) = &sent(&fx)[0] else {
        unreachable!()
    };
    assert_eq!(
        (gap.from_seq, gap.to_seq, gap.reason),
        (2, 3, GapReason::Missing)
    );
    let before = r.context().seq();
    r.handle(3, scene(4, "cup"));
    assert_eq!(
        r.context().seq(),
        before,
        "duplicate observation is not committed"
    );
}

#[test]
fn replay_is_explicitly_unavailable_with_snapshot_when_nothing_is_retained() {
    let mut cfg = SessionConfig::new("sess_1");
    cfg.replay_events = 0;
    let mut r = SessionReducer::new(cfg, 0);
    r.welcome(0);
    let fx = r.handle(
        1,
        frame(
            1,
            None,
            ClientMessage::RuntimeReplay(RuntimeReplay {
                after_server_seq: 0,
            }),
        ),
    );
    assert_eq!(types(&fx), vec!["runtime.error", "runtime.snapshot"]);
    let ServerMessage::RuntimeError(err) = &sent(&fx)[0] else {
        unreachable!()
    };
    assert_eq!(err.code, ErrorCode::ReplayUnavailable);
}

#[test]
fn wrong_session_is_refused() {
    let mut r = reducer();
    let Event::Client { mut frame } = text(1, "hi") else {
        unreachable!()
    };
    frame.session_id = "other".into();
    let fx = r.handle(1, Event::Client { frame });
    let ServerMessage::RuntimeError(err) = &sent(&fx)[0] else {
        unreachable!()
    };
    assert_eq!(err.code, ErrorCode::WrongSession);
}

#[derive(Clone, Debug)]
enum Op {
    UserText,
    Interrupt,
    Chunk { stale_by: u64 },
    Done,
    Spawn { survives: bool },
    Finish { task: u64, commit: bool },
    Scene,
    Tick { ms: u64 },
    Detach,
    Reattach,
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        Just(Op::UserText),
        Just(Op::Interrupt),
        (0u64..3).prop_map(|stale_by| Op::Chunk { stale_by }),
        Just(Op::Done),
        any::<bool>().prop_map(|survives| Op::Spawn { survives }),
        (1u64..8, any::<bool>()).prop_map(|(task, commit)| Op::Finish { task, commit }),
        Just(Op::Scene),
        (0u64..50).prop_map(|ms| Op::Tick { ms }),
        Just(Op::Detach),
        Just(Op::Reattach),
    ]
}

proptest! {
    /// Under any interleaving, detach and reattach included: no stale delta after
    /// invalidation, gap-free server_seq, terminal tasks never change state, the background
    /// bound holds, and while detached nothing is generated for the old output and only
    /// detach-surviving tasks run.
    #[test]
    fn reducer_invariants(ops in prop::collection::vec(op(), 1..120)) {
        let mut cfg = SessionConfig::new("sess_1");
        cfg.limits.max_background_tasks = 2;
        let mut r = SessionReducer::new(cfg, 0);
        let mut checker = InvariantChecker::default();
        for e in r.welcome(0) { checker.observe(&e, r.generation()).map_err(TestCaseError::fail)?; }
        let mut now = 0;
        let (mut user_seq, mut cam_seq, mut cmd) = (0, 0, 0);
        let mut output: Option<(String, u64)> = None;
        let mut epoch = 1;
        for op in ops {
            now += 1;
            let event = match op {
                Op::UserText => { user_seq += 1; text(user_seq, "hi") }
                Op::Interrupt => { cmd += 1; interrupt(&format!("c{cmd}"), r.generation()) }
                Op::Chunk { stale_by } => match &output {
                    Some((id, g)) => chunk(id, g.saturating_sub(stale_by), "x"),
                    None => Event::Tick,
                },
                Op::Done => match &output {
                    Some((id, g)) => Event::OutputDone { output_id: id.clone(), generation: *g },
                    None => Event::Tick,
                },
                Op::Spawn { survives } => Event::SpawnTask { spec: TaskSpec {
                    name: "t".into(), reads: vec!["obs.camera".into()], lane: Lane::Background,
                    deadline_ms: Some(40),
                    survives: if survives { Survives::Interrupt } else { Survives::Turn },
                    args: serde_json::Value::Null,
                }},
                Op::Finish { task, commit } => Event::TaskFinished { task_id: task, outcome: if commit {
                    TaskOutcome::Commit { key: "scene.identified".into(), value: json!(task) }
                } else { TaskOutcome::Done } },
                Op::Scene => { cam_seq += 1; scene(cam_seq, "obj") }
                Op::Tick { ms } => { now += ms; Event::Tick }
                Op::Detach => Event::Detach,
                Op::Reattach => {
                    if r.is_detached() { epoch += 1; Event::Attach { epoch } } else { Event::Tick }
                }
            };
            // Client frames come from the current attachment.
            let event = match event {
                Event::Client { mut frame } => { frame.attachment_epoch = epoch; Event::Client { frame } }
                e => e,
            };
            let terminal_before: Vec<(u64, TaskState)> = r.tasks().filter(|t| t.state.is_terminal()).map(|t| (t.id, t.state)).collect();
            let fx = r.handle(now, event);
            for e in &fx {
                checker.observe(e, r.generation()).map_err(TestCaseError::fail)?;
                if let Effect::Respond { output_id, generation, .. } = e { output = Some((output_id.clone(), *generation)); }
            }
            for (id, state) in terminal_before {
                prop_assert_eq!(r.task(id).unwrap().state, state);
            }
            let running = r.tasks().filter(|t| t.lane == Lane::Background && t.state == TaskState::Running).count();
            prop_assert!(running <= 2);
            if r.is_detached() {
                prop_assert!(r.tasks().all(|t| t.survives == Survives::Detach
                    || !matches!(t.state, TaskState::Queued | TaskState::Running)
                    || t.origin_generation >= r.generation()));
            }
        }
    }
}

#[test]
fn spawn_args_reach_start_task_and_model_failure_closes_output() {
    let mut r = reducer();
    let fx = r.handle(
        0,
        Event::SpawnTask {
            spec: TaskSpec {
                name: "lookup".into(),
                reads: vec![],
                lane: Lane::Background,
                deadline_ms: None,
                survives: Survives::Interrupt,
                args: serde_json::json!({"q": "cup"}),
            },
        },
    );
    assert!(
        fx.iter()
            .any(|e| matches!(e, Effect::StartTask { args, .. } if args["q"] == "cup"))
    );

    let fx = r.handle(1, text(1, "hi"));
    let (output_id, generation) = fx
        .iter()
        .find_map(|e| match e {
            Effect::Respond {
                output_id,
                generation,
                ..
            } => Some((output_id.clone(), *generation)),
            _ => None,
        })
        .unwrap();
    let fx = r.handle(
        2,
        Event::OutputFailed {
            output_id: output_id.clone(),
            generation,
            reason: "HTTP 500".into(),
        },
    );
    let err = fx.iter().find_map(|e| match e {
        Effect::Send(f) => match &f.body {
            ServerMessage::RuntimeError(err) => Some(err.clone()),
            _ => None,
        },
        _ => None,
    });
    let err = err.expect("runtime.error");
    assert_eq!(err.code, ErrorCode::ModelFailed);
    assert_eq!(err.retry, RetryScope::SameCommand);
    // The output is closed: later chunks are fenced.
    let fx = r.handle(
        3,
        Event::OutputChunk {
            output_id,
            generation,
            text: "late".into(),
        },
    );
    assert!(fx.is_empty());

    let fx = r.handle(
        4,
        Event::Reject {
            code: ErrorCode::InvalidFrame,
            message: "not json".into(),
        },
    );
    assert!(matches!(&fx[..], [Effect::Send(f)] if f.body.type_name() == "runtime.error"));
}

fn speech_format() -> AudioOutputFormat {
    AudioOutputFormat {
        binary_id: 1,
        codec: AudioCodec::PcmS16le,
        sample_rate: 24_000,
        channels: 1,
    }
}

fn welcome_audio(
    features: &[&str],
    format: Option<AudioOutputFormat>,
) -> Option<AudioOutputFormat> {
    let mut cfg = SessionConfig::new("sess_1");
    cfg.features = features.iter().map(|f| (*f).to_owned()).collect();
    cfg.audio_output = format;
    let mut r = SessionReducer::new(cfg, 0);
    let effects = r.welcome(0);
    let Some(Effect::Send(f)) = effects.first() else {
        panic!("no welcome")
    };
    let ServerMessage::RuntimeWelcome(w) = &f.body else {
        panic!("not a welcome")
    };
    assert_eq!(w.audio_output.as_ref(), r.audio_output());
    w.audio_output.clone()
}

#[test]
fn welcome_announces_audio_output_only_when_negotiated_with_a_format() {
    assert_eq!(
        welcome_audio(
            &["text.control", FEATURE_AUDIO_OUTPUT],
            Some(speech_format())
        ),
        Some(speech_format())
    );
    assert_eq!(
        welcome_audio(&["text.control"], Some(speech_format())),
        None
    );
    assert_eq!(
        welcome_audio(&["text.control", FEATURE_AUDIO_OUTPUT], None),
        None
    );
}

#[test]
fn output_audio_frames_carry_generation_chunk_and_sequence() {
    let mut cfg = SessionConfig::new("sess_1");
    cfg.features.push(FEATURE_AUDIO_OUTPUT.into());
    cfg.audio_output = Some(speech_format());
    let mut r = SessionReducer::new(cfg, 0);
    r.welcome(0);
    r.handle(1, text(1, "hi"));
    let generation = r.generation();
    r.handle(
        2,
        Event::OutputChunk {
            output_id: "out_1".into(),
            generation,
            text: "Hi. ".into(),
        },
    );
    let mut frames = Vec::new();
    for (last, payload) in [(false, vec![1u8, 0]), (true, vec![2, 0, 3, 0])] {
        let effects = r.handle(
            3,
            Event::OutputAudio {
                output_id: "out_1".into(),
                generation,
                chunk_seq: 1,
                last,
                payload,
            },
        );
        let [Effect::SendMedia(bytes)] = effects.as_slice() else {
            panic!("expected one media frame, got {effects:?}")
        };
        frames.push(bytes.clone());
    }
    let a = binary::decode_output(&frames[0]).unwrap();
    let b = binary::decode_output(&frames[1]).unwrap();
    assert_eq!(
        (a.seq, a.generation, a.chunk_seq, a.last_in_chunk),
        (1, generation, 1, false)
    );
    assert_eq!((b.seq, b.chunk_seq, b.last_in_chunk), (2, 1, true));
    assert_eq!(b.payload, &[2, 0, 3, 0]);
    assert_eq!(a.binary_id, 1);
    assert_eq!(r.counters().fenced_audio, 0);
}

#[test]
fn output_audio_header_round_trips_and_rejects_bad_input() {
    let frame = binary::OutputAudioFrame {
        binary_id: 7,
        seq: u32::MAX,
        generation: u64::MAX - 1,
        chunk_seq: 1 << 40,
        last_in_chunk: true,
        payload: &[9, 8, 7],
    };
    let bytes = binary::encode_output(&frame);
    assert_eq!(bytes.len(), binary::OUTPUT_HEADER_LEN + 3);
    assert_eq!(binary::decode_output(&bytes).unwrap(), frame);
    assert_eq!(
        binary::decode_output(&bytes[..10]),
        Err(binary::BinaryError::Short)
    );
    let mut bad = bytes.clone();
    bad[1] = 0b10;
    assert_eq!(
        binary::decode_output(&bad),
        Err(binary::BinaryError::Reserved)
    );
    let mut zero = bytes.clone();
    zero[4..8].copy_from_slice(&[0; 4]);
    assert_eq!(
        binary::decode_output(&zero),
        Err(binary::BinaryError::ZeroSeq)
    );
    // Input frames are not output frames, and the reverse.
    assert!(matches!(
        binary::decode_output(&binary::encode(1, 1, &[0; 20])),
        Err(binary::BinaryError::Kind(1))
    ));
    assert!(matches!(
        binary::decode(&bytes),
        Err(binary::BinaryError::Kind(2))
    ));
}
