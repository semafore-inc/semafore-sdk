use semafore_protocol::*;
use serde_json::json;
use std::path::PathBuf;

/// The two example frames from Plan 29 D2 parse into the typed protocol.
#[test]
fn plan29_example_frames_round_trip() {
    let interrupt = json!({
        "v": "1.0", "type": "interaction.interrupt", "session_id": "sess_42",
        "attachment_epoch": 2, "command_window": "cw_8", "command_id": "cmd_56",
        "payload": {"generation": 9}
    });
    let frame: ClientFrame = serde_json::from_value(interrupt.clone()).unwrap();
    assert_eq!(frame.command_id.as_deref(), Some("cmd_56"));
    assert_eq!(
        frame.body,
        ClientMessage::InteractionInterrupt(InteractionInterrupt { generation: 9 })
    );
    assert_eq!(serde_json::to_value(&frame).unwrap(), interrupt);

    let invalidated = json!({
        "v": "1.0", "type": "output.invalidated", "session_id": "sess_42",
        "attachment_epoch": 2, "server_seq": 104, "reply_to": "cmd_56",
        "payload": {"generation": 9, "next_generation": 10, "reason": "user_interrupt"}
    });
    let frame: ServerFrame = serde_json::from_value(invalidated.clone()).unwrap();
    assert_eq!(frame.body.type_name(), "output.invalidated");
    assert_eq!(serde_json::to_value(&frame).unwrap(), invalidated);
}

#[test]
fn observation_payloads_parse() {
    let text = json!({
        "v": "1.0", "type": "observation.submit", "session_id": "s", "attachment_epoch": 1,
        "payload": {"track_id": "user.text", "track_seq": 1, "captured_at": 0,
                    "data": {"kind": "text", "text": "hello"}}
    });
    let frame: ClientFrame = serde_json::from_value(text).unwrap();
    assert!(matches!(
        frame.body,
        ClientMessage::ObservationSubmit(ObservationSubmit {
            data: ObservationData::Text { .. },
            ..
        })
    ));
}

#[test]
fn unknown_message_type_is_rejected() {
    let bad = json!({"v": "1.0", "type": "made.up", "session_id": "s", "attachment_epoch": 1, "payload": {}});
    assert!(serde_json::from_value::<ClientFrame>(bad).is_err());
}

fn supported() -> Supported {
    Supported {
        versions: vec!["1.0".into()],
        features: vec!["text.control".into(), "task.status".into()],
    }
}

#[test]
fn negotiation_keeps_required_and_supported_optional() {
    let hello = RuntimeHello {
        versions: vec!["1.0".into(), "0.9".into()],
        required: vec!["text.control".into()],
        optional: vec!["task.status".into(), "audio.duplex".into()],
        media_profiles: vec![],
    };
    let n = negotiate(&hello, &supported()).unwrap();
    assert_eq!(n.version, "1.0");
    assert_eq!(
        n.features,
        vec!["task.status".to_string(), "text.control".to_string()]
    );
}

#[test]
fn negotiation_refuses_unsupported_required_feature() {
    let hello = RuntimeHello {
        versions: vec!["1.0".into()],
        required: vec!["audio.duplex".into()],
        ..Default::default()
    };
    let err = negotiate(&hello, &supported()).unwrap_err();
    assert_eq!(err.code, ErrorCode::UnsupportedRequiredFeature);
}

#[test]
fn negotiation_refuses_incompatible_version() {
    let hello = RuntimeHello {
        versions: vec!["2.0".into()],
        ..Default::default()
    };
    assert_eq!(
        negotiate(&hello, &supported()).unwrap_err().code,
        ErrorCode::UnsupportedVersion
    );
}

/// The committed JSON Schemas match the Rust types. Regenerate with `SEMAFORE_BLESS=1`.
#[test]
fn committed_schemas_match_types() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../protocol/runtime/v1");
    let bless = std::env::var_os("SEMAFORE_BLESS").is_some();
    let mut drift = Vec::new();
    for (name, schema) in schemas() {
        let path = dir.join(name);
        let rendered = serde_json::to_string_pretty(&schema).unwrap() + "\n";
        if bless {
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(&path, &rendered).unwrap();
            continue;
        }
        match std::fs::read_to_string(&path) {
            Ok(existing) if existing == rendered => {}
            _ => drift.push(name),
        }
    }
    assert!(
        drift.is_empty(),
        "protocol/runtime/v1 is out of date for {drift:?}; run `SEMAFORE_BLESS=1 cargo test -p semafore-protocol`"
    );
}

#[test]
fn track_open_takes_audio_or_image_codecs() {
    let audio: TrackOpen = serde_json::from_value(serde_json::json!({
        "track_id": "mic", "binary_id": 1, "codec": "pcm_s16le", "sample_rate": 16000, "channels": 1
    }))
    .unwrap();
    assert_eq!(audio.codec, TrackCodec::Audio(AudioCodec::PcmS16le));
    let camera: TrackOpen = serde_json::from_value(serde_json::json!({
        "track_id": "camera", "binary_id": 2, "codec": "webp"
    }))
    .unwrap();
    assert_eq!(camera.codec, TrackCodec::Image(ImageCodec::Webp));
    assert_eq!((camera.sample_rate, camera.channels), (0, 0));
    let wire = serde_json::to_value(&camera).unwrap();
    assert_eq!(wire["codec"], "webp");
    assert!(
        serde_json::from_value::<TrackOpen>(serde_json::json!({
            "track_id": "x", "binary_id": 3, "codec": "gif"
        }))
        .is_err()
    );
}

#[test]
fn image_signatures() {
    assert!(ImageCodec::Jpeg.matches(&[0xFF, 0xD8, 0xFF, 0xE0]));
    assert!(!ImageCodec::Jpeg.matches(b"\x89PNG\r\n\x1a\n"));
    assert!(ImageCodec::Png.matches(b"\x89PNG\r\n\x1a\nIHDR"));
    assert!(ImageCodec::Webp.matches(b"RIFF\0\0\0\0WEBPVP8 "));
    assert!(!ImageCodec::Webp.matches(b"RIFF\0\0\0\0WAVE"));
    assert!(!ImageCodec::Png.matches(b""));
    assert_eq!(ImageCodec::Webp.media_type(), "image/webp");
}
