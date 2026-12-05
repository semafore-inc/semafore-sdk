//! Media building blocks for the Semafore Runtime (Plan 30 S2).
//!
//! Everything here is synchronous, allocation-light and deterministic: time comes from sample
//! counts and sequence numbers, never from a wall clock. That keeps voice behavior replayable on
//! the kernel's virtual clock and lets the same code run inside a graph node or a test.
//!
//! - [`aec`]: echo cancellation against the agent's own spoken output.
//! - [`pcm`]: interleaved 16-bit PCM frames, decoding and mono downmix.
//! - [`resample`]: a streaming resampler whose output does not depend on how input is chunked.
//! - [`vad`]: the [`vad::Vad`] trait, an adaptive energy detector and a fixed-size framer.
//!   A Silero model plugs in behind the same trait.
//! - [`turn`]: endpointing and barge-in from speech probabilities.
//! - [`jitter`]: a bounded ordered window that releases frames in order and reports gaps.
//! - `opus` (feature `opus`, on by default): Opus packets through the reference libopus.
//! - `silero` (feature `silero`): Silero VAD on tract, behind the [`vad::Vad`] trait.
//! - [`segment`]: speakable segments (sentences, long clauses) from streamed model text.

pub mod aec;
pub mod jitter;
#[cfg(feature = "opus")]
pub mod opus;
pub mod pcm;
pub mod resample;
pub mod segment;
#[cfg(feature = "silero")]
pub mod silero;
pub mod turn;
pub mod vad;
