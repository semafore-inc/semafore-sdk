//! Deterministic conformance harness.
//!
//! A transcript is a language-neutral JSON script (`protocol/runtime/conformance/*.json`):
//! timed reducer [`Event`]s, each with the ordered server message types it must produce.
//! The same transcripts will drive the Python and TypeScript bindings.
//!
//! Every run also checks invariants that hold for any input:
//! - no `output.delta` for a generation that was already invalidated or completed;
//! - every `output.delta` belongs to the reducer's current generation when sent;
//! - `server_seq` increases by exactly one per event.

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
    if let Some(ttl) = t.session.command_window_ttl_ms {
        cfg.command_window_ttl_ms = ttl;
    }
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
        let mut kinds = Vec::new();
        for e in &effects {
            checker.observe(e, reducer.generation())?;
            if let Effect::Send(f) = e {
                sent.push(f.body.type_name().to_owned());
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
        for e in effects {
            record(&mut run, e);
        }
    }
    Ok(run)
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
}

impl InvariantChecker {
    pub fn observe(&mut self, e: &Effect, current_generation: u64) -> Result<(), String> {
        let Effect::Send(f) = e else { return Ok(()) };
        if f.server_seq != self.last_seq + 1 {
            return Err(format!(
                "server_seq jumped from {} to {}",
                self.last_seq, f.server_seq
            ));
        }
        self.last_seq = f.server_seq;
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
        Ok(())
    }
}
