//! Silero VAD (v5 and later, 16 kHz) on tract, a pure-Rust ONNX runtime.
//!
//! The model is not bundled: load the published `silero_vad_16k_op15.onnx` (MIT, from
//! `snakers4/silero-vad`) with [`SileroModel::load`]. One loaded model is shared by every track;
//! each [`SileroVad`] keeps its own recurrent state, so tracks never influence each other.
//!
//! Each 512-sample frame (32 ms) is scored with the last 64 samples of the frame before it as
//! context, as the reference implementation does.

use crate::vad::Vad;
use std::path::Path;
use tract_onnx::prelude::*;

/// Rate the model runs at.
pub const SILERO_RATE: u32 = 16_000;
/// Samples scored per frame.
pub const SILERO_FRAME: usize = 512;
/// Samples of the previous frame prepended as context.
const CONTEXT: usize = 64;
/// Recurrent state: `[2, batch, 128]`.
const STATE: usize = 2 * 128;

#[derive(Debug, thiserror::Error)]
pub enum SileroError {
    #[error("cannot load the Silero model from {path}: {reason}")]
    Load { path: String, reason: String },
    #[error("the file is not a Silero VAD model this runtime understands: {0}")]
    Shape(String),
}

type Plan = TypedRunnableModel;

/// A loaded Silero model, cheap to clone (the plan is reference counted) and shared across
/// tracks.
#[derive(Clone)]
pub struct SileroModel {
    plan: std::sync::Arc<Plan>,
}

impl std::fmt::Debug for SileroModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SileroModel")
    }
}

impl SileroModel {
    /// Loads and optimizes the model, then checks it scores a frame of silence.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, SileroError> {
        let path = path.as_ref();
        let load = |reason: String| SileroError::Load {
            path: path.display().to_string(),
            reason,
        };
        let plan = tract_onnx::onnx()
            .model_for_path(path)
            .and_then(|m| m.with_input_fact(0, f32::fact([1, SILERO_FRAME + CONTEXT]).into()))
            .and_then(|m| m.with_input_fact(1, f32::fact([2, 1, 128]).into()))
            .and_then(|m| m.with_input_fact(2, i64::scalar_fact().into()))
            .and_then(|m| m.into_optimized())
            .and_then(|m| m.into_runnable())
            .map_err(|e| load(format!("{e:#}")))?;
        let model = Self { plan };
        let (p, state) = model
            .score(&[0.0; SILERO_FRAME + CONTEXT], &[0.0; STATE])
            .map_err(|e| SileroError::Shape(format!("{e:#}")))?;
        if !(0.0..=1.0).contains(&p) || state.len() != STATE {
            return Err(SileroError::Shape(format!(
                "probability {p}, state of {} values",
                state.len()
            )));
        }
        Ok(model)
    }

    /// Runs one frame (with context) from `state`; returns the probability and the new state.
    fn score(&self, input: &[f32], state: &[f32]) -> TractResult<(f32, Vec<f32>)> {
        let x = Tensor::from_shape(&[1, input.len()], input)?;
        let s = Tensor::from_shape(&[2, 1, 128], state)?;
        let out = self.plan.run(tvec!(
            x.into_tvalue(),
            s.into_tvalue(),
            tensor0(i64::from(SILERO_RATE)).into_tvalue()
        ))?;
        let p = out[0]
            .to_plain_array_view::<f32>()?
            .iter()
            .next()
            .copied()
            .ok_or_else(|| TractError::msg("empty probability"))?;
        let state = out[1]
            .to_plain_array_view::<f32>()?
            .iter()
            .copied()
            .collect();
        Ok((p, state))
    }

    /// A detector for one stream.
    pub fn detector(&self) -> SileroVad {
        SileroVad {
            model: self.clone(),
            state: vec![0.0; STATE],
            context: vec![0.0; CONTEXT],
            input: Vec::with_capacity(SILERO_FRAME + CONTEXT),
            errors: 0,
        }
    }
}

/// Silero speech detection for one stream at 16 kHz, 32 ms frames.
#[derive(Debug)]
pub struct SileroVad {
    model: SileroModel,
    state: Vec<f32>,
    context: Vec<f32>,
    input: Vec<f32>,
    errors: u64,
}

impl SileroVad {
    /// Frames the model failed on; each scored as silence.
    pub fn errors(&self) -> u64 {
        self.errors
    }
}

impl Vad for SileroVad {
    fn sample_rate(&self) -> u32 {
        SILERO_RATE
    }

    fn frame_len(&self) -> usize {
        SILERO_FRAME
    }

    fn speech_probability(&mut self, frame: &[f32]) -> f32 {
        self.input.clear();
        self.input.extend_from_slice(&self.context);
        self.input.extend_from_slice(frame);
        self.context
            .copy_from_slice(&frame[frame.len() - CONTEXT..]);
        match self.model.score(&self.input, &self.state) {
            Ok((p, state)) => {
                self.state = state;
                p
            }
            Err(_) => {
                // A failed frame is silence; the stream state starts over.
                self.errors += 1;
                self.reset();
                0.0
            }
        }
    }

    fn reset(&mut self) {
        self.state.fill(0.0);
        self.context.fill(0.0);
    }
}
