//! Deterministic conformance harness.
//!
//! A transcript is a language-neutral JSON script (`protocol/runtime/conformance/*.json`):
//! timed reducer [`Event`]s, each with the ordered server message types it must produce.
//! The same transcripts will drive the Python and TypeScript bindings.
//!
//! Every run also checks invariants that hold for any input:
//! - no `output.delta` for a generation that was already invalidated or completed;
//! - every `output.delta` belongs to the reducer's current generation when sent;
//! - `server_seq` increases by exactly one per event, except replayed events
//!   (`runtime.replay`), which must repeat an earlier event exactly.

use crate::reducer::{Effect, Event, SessionConfig, SessionReducer};
use semafore_protocol::{ServerFrame, ServerMessage};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Transcript {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub session: SessionOverrides,
    pub steps: Vec<Step>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SessionOverrides {
    pub session_id: Option<String>,
    pub attachment_epoch: Option<u64>,
    pub max_background_tasks: Option<u32>,
    pub command_window_ttl_ms: Option<u64>,
    /// Reliable events kept for `runtime.replay` (0 keeps none).
    pub replay_events: Option<usize>,
    /// Negotiated features. Defaults to the runtime's base features.
    pub features: Option<Vec<String>>,
    /// Spoken-output format, used when `audio.output` is negotiated.
    pub audio_output: Option<semafore_protocol::AudioOutputFormat>,
    /// World stream format, used when `world.stream` is negotiated.
    pub world: Option<semafore_protocol::WorldOutputFormat>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Step {
    pub at_ms: u64,
    #[serde(flatten)]
    pub event: Event,
    /// Ordered wire `type`s this step must send. Omit to skip the check.
    #[serde(default)]
    pub expect: Option<Vec<String>>,
    /// Ordered effect kinds this step must produce (`respond`, `start_task`, ...).
    #[serde(default)]
    pub expect_effects: Option<Vec<String>>,
    /// Per sent frame, an object the frame's `payload` must contain (`null` skips a frame).
    #[serde(default)]
    pub expect_payloads: Option<Vec<serde_json::Value>>,
}

/// Everything a run produced, for further assertions.
#[derive(Debug, Default)]
pub struct Run {
    pub frames: Vec<ServerFrame>,
    pub effects: Vec<Effect>,
}

pub fn effect_kind(e: &Effect) -> &'static str {
    match e {
        Effect::Send(_) => "send",
        Effect::CancelGeneration { .. } => "cancel_generation",
        Effect::Respond { .. } => "respond",
        Effect::StartTask { .. } => "start_task",
        Effect::CancelTask { .. } => "cancel_task",
        Effect::ContextChanged { .. } => "context_changed",
        Effect::OpenAudioTrack(_) => "open_audio_track",
        Effect::CloseAudioTrack { .. } => "close_audio_track",
        Effect::OpenImageTrack(_) => "open_image_track",
        Effect::CloseImageTrack { .. } => "close_image_track",
        Effect::KeepImage { .. } => "keep_image",
        Effect::SendMedia(_) => "send_media",
        Effect::Decide { .. } => "decide",
        Effect::WorldAction { .. } => "world_action",
        Effect::WorldReset { .. } => "world_reset",
        Effect::WorldPause { .. } => "world_pause",
    }
}

/// Runs a transcript and checks its expectations and the global invariants.
pub fn run_transcript(t: &Transcript) -> Result<Run, String> {
    let mut cfg = SessionConfig::new(
        t.session
            .session_id
            .clone()
            .unwrap_or_else(|| "sess_1".into()),
    );
    if let Some(e) = t.session.attachment_epoch {
        cfg.attachment_epoch = e;
    }
    if let Some(n) = t.session.max_background_tasks {
        cfg.limits.max_background_tasks = n;
    }
    if let Some(n) = t.session.replay_events {
        cfg.replay_events = n;
    }
    if let Some(ttl) = t.session.command_window_ttl_ms {
        cfg.command_window_ttl_ms = ttl;
    }
    if let Some(features) = &t.session.features {
        cfg.features = features.clone();
    }
    cfg.audio_output = t.session.audio_output.clone();
    cfg.world = t.session.world.clone();
    let mut reducer = SessionReducer::new(cfg, 0);
    let mut checker = InvariantChecker::default();
    let mut run = Run::default();

    for e in reducer.welcome(0) {
        checker.observe(&e, reducer.generation())?;
        record(&mut run, e);
    }
    for (i, step) in t.steps.iter().enumerate() {
        let effects = reducer.handle(step.at_ms, step.event.clone());
        let mut sent = Vec::new();
        let mut payloads = Vec::new();
        let mut kinds = Vec::new();
        for e in &effects {
            checker.observe(e, reducer.generation())?;
            if let Effect::Send(f) = e {
                sent.push(f.body.type_name().to_owned());
                let wire = serde_json::to_value(f).map_err(|e| e.to_string())?;
                payloads.push(wire.get("payload").cloned().unwrap_or_default());
            } else {
                kinds.push(effect_kind(e).to_owned());
            }
        }
        if let Some(expect) = &step.expect
            && &sent != expect
        {
            return Err(format!(
                "{}: step {i}: sent {sent:?}, expected {expect:?}",
                t.name
            ));
        }
        if let Some(expect) = &step.expect_effects
            && &kinds != expect
        {
            return Err(format!(
                "{}: step {i}: effects {kinds:?}, expected {expect:?}",
                t.name
            ));
        }
        if let Some(expect) = &step.expect_payloads {
            if expect.len() > payloads.len() {
                return Err(format!(
                    "{}: step {i}: {} payload checks for {} sent frames",
                    t.name,
                    expect.len(),
                    payloads.len()
                ));
            }
            for (j, (want, got)) in expect.iter().zip(&payloads).enumerate() {
                if !want.is_null() && !contains(got, want) {
                    return Err(format!(
                        "{}: step {i}: frame {j} payload {got} does not contain {want}",
                        t.name
                    ));
                }
            }
        }
        for e in effects {
            record(&mut run, e);
        }
    }
    Ok(run)
}

/// True when every field of `want` is present in `got` with a matching value.
/// Objects match recursively; any other value must be equal.
pub fn contains(got: &serde_json::Value, want: &serde_json::Value) -> bool {
    match (got, want) {
        (serde_json::Value::Object(g), serde_json::Value::Object(w)) => w
            .iter()
            .all(|(k, v)| g.get(k).is_some_and(|gv| contains(gv, v))),
        _ => got == want,
    }
}

fn record(run: &mut Run, e: Effect) {
    if let Effect::Send(f) = &e {
        run.frames.push(f.clone());
    }
    run.effects.push(e);
}

/// Checks the transcript-independent invariants over a stream of effects.
#[derive(Default)]
pub struct InvariantChecker {
    last_seq: u64,
    closed: BTreeSet<u64>,
    last_media_seq: u32,
    /// Last `output.delta` chunk sent per generation.
    sent_chunks: std::collections::BTreeMap<u64, u64>,
    /// Every event sent, by `server_seq`, to check replays against.
    sent: std::collections::BTreeMap<u64, (Option<String>, ServerMessage)>,
}

impl InvariantChecker {
    pub fn observe(&mut self, e: &Effect, current_generation: u64) -> Result<(), String> {
        if let Effect::SendMedia(bytes) = e {
            return self.observe_media(bytes, current_generation);
        }
        let Effect::Send(f) = e else { return Ok(()) };
        if f.server_seq <= self.last_seq && f.server_seq > 0 {
            let original = self.sent.get(&f.server_seq);
            if original != Some(&(f.reply_to.clone(), f.body.clone())) {
                return Err(format!(
                    "replayed server_seq {} differs from the original",
                    f.server_seq
                ));
            }
            return Ok(());
        }
        if f.server_seq != self.last_seq + 1 {
            return Err(format!(
                "server_seq jumped from {} to {}",
                self.last_seq, f.server_seq
            ));
        }
        self.last_seq = f.server_seq;
        self.sent
            .insert(f.server_seq, (f.reply_to.clone(), f.body.clone()));
        match &f.body {
            ServerMessage::OutputDelta(d) => {
                if self.closed.contains(&d.generation) {
                    return Err(format!(
                        "output.delta for closed generation {}",
                        d.generation
                    ));
                }
                if d.generation != current_generation {
                    return Err(format!(
                        "output.delta generation {} is not current {current_generation}",
                        d.generation
                    ));
                }
            }
            ServerMessage::OutputInvalidated(inv) => {
                self.closed.extend(0..=inv.generation);
            }
            _ => {}
        }
        if let ServerMessage::OutputDelta(d) = &f.body {
            self.sent_chunks.insert(d.generation, d.chunk_seq);
        }
        Ok(())
    }

    /// Output audio: never for a closed or non-current generation, a frame sequence that
    /// increases by one, and only for chunks whose text was already sent.
    fn observe_media(&mut self, bytes: &[u8], current_generation: u64) -> Result<(), String> {
        let frame = semafore_protocol::binary::decode_output(bytes)
            .map_err(|e| format!("send_media is not an output audio frame: {e}"))?;
        if frame.seq != self.last_media_seq + 1 {
            return Err(format!(
                "output audio seq jumped from {} to {}",
                self.last_media_seq, frame.seq
            ));
        }
        self.last_media_seq = frame.seq;
        if self.closed.contains(&frame.generation) || frame.generation != current_generation {
            return Err(format!(
                "output audio for generation {} (current {current_generation})",
                frame.generation
            ));
        }
        let sent = self
            .sent_chunks
            .get(&frame.generation)
            .copied()
            .unwrap_or(0);
        if frame.chunk_seq > sent {
            return Err(format!(
                "output audio for chunk {} before its text (sent through {sent})",
                frame.chunk_seq
            ));
        }
        Ok(())
    }
}
