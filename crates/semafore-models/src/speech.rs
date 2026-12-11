//! Speech synthesis: the [`SpeechModel`] trait, an OpenAI-compatible provider and a fake.
//!
//! A speech model turns one text segment into mono signed 16-bit PCM at the rate it declares in
//! [`SpeechModel::format`]. It streams audio in pieces of any size; the runtime frames them.

use crate::{BoxFuture, ModelError};
use futures_util::StreamExt;
use serde_json::json;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Output format of a speech model: always mono `s16`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechFormat {
    pub sample_rate: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpeechRequest {
    pub text: String,
    /// Provider voice name; `None` uses the provider's configured default.
    pub voice: Option<String>,
    pub context: Option<crate::ProviderContext>,
}

/// A streaming text-to-speech model.
pub trait SpeechModel: Send + Sync + 'static {
    fn name(&self) -> &str;
    fn format(&self) -> SpeechFormat;
    /// Streams samples for `request` into `audio` until done, failed or `cancel` fires.
    /// Returning early on cancellation is success, not an error.
    fn synthesize(
        &self,
        request: SpeechRequest,
        audio: mpsc::Sender<Vec<i16>>,
        cancel: CancellationToken,
    ) -> BoxFuture<Result<(), ModelError>>;
}

/// OpenAI-compatible speech (`POST {base_url}/audio/speech` with `response_format: "pcm"`).
///
/// OpenAI returns raw 24 kHz mono `s16le`; compatible servers may use another rate, given to
/// [`OpenAiSpeech::with_sample_rate`].
#[derive(Clone)]
pub struct OpenAiSpeech {
    model: String,
    voice: String,
    base_url: String,
    api_key: Option<String>,
    sample_rate: u32,
    client: reqwest::Client,
}

impl std::fmt::Debug for OpenAiSpeech {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never print the API key.
        f.debug_struct("OpenAiSpeech")
            .field("model", &self.model)
            .field("voice", &self.voice)
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "<set>"))
            .field("sample_rate", &self.sample_rate)
            .finish()
    }
}

impl OpenAiSpeech {
    pub fn new(
        model: impl Into<String>,
        voice: impl Into<String>,
        base_url: impl Into<String>,
        api_key: Option<String>,
    ) -> Result<Self, ModelError> {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .build()
            .map_err(|e| ModelError::Config(e.to_string()))?;
        Ok(Self {
            model: model.into(),
            voice: voice.into(),
            base_url: base_url.into().trim_end_matches('/').to_owned(),
            api_key: api_key.filter(|k| !k.is_empty()),
            sample_rate: 24_000,
            client,
        })
    }

    /// Reads the key from the named environment variable, if it is set.
    pub fn from_env(
        model: impl Into<String>,
        voice: impl Into<String>,
        base_url: impl Into<String>,
        api_key_env: &str,
    ) -> Result<Self, ModelError> {
        Self::new(model, voice, base_url, std::env::var(api_key_env).ok())
    }

    /// The rate of the PCM the server returns (OpenAI: 24 kHz).
    pub fn with_sample_rate(mut self, sample_rate: u32) -> Result<Self, ModelError> {
        if sample_rate == 0 {
            return Err(ModelError::Config("sample_rate must be positive".into()));
        }
        self.sample_rate = sample_rate;
        Ok(self)
    }
}

impl SpeechModel for OpenAiSpeech {
    fn name(&self) -> &str {
        &self.model
    }

    fn format(&self) -> SpeechFormat {
        SpeechFormat {
            sample_rate: self.sample_rate,
        }
    }

    fn synthesize(
        &self,
        request: SpeechRequest,
        audio: mpsc::Sender<Vec<i16>>,
        cancel: CancellationToken,
    ) -> BoxFuture<Result<(), ModelError>> {
        let voice = request.voice.unwrap_or_else(|| self.voice.clone());
        let body = json!({
            "model": self.model,
            "input": request.text,
            "voice": voice,
            "response_format": "pcm",
        });
        let url = format!("{}/audio/speech", self.base_url);
        let mut req = self.client.post(url).json(&body);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }
        Box::pin(async move {
            let response = tokio::select! {
                _ = cancel.cancelled() => return Ok(()),
                r = req.send() => r.map_err(|e| ModelError::Request(e.to_string()))?,
            };
            let status = response.status();
            if !status.is_success() {
                let body = response.text().await.unwrap_or_default();
                let body: String = body.chars().take(500).collect();
                return Err(ModelError::Status {
                    status: status.as_u16(),
                    body,
                });
            }
            let mut stream = response.bytes_stream();
            let mut decoder = PcmDecoder::default();
            loop {
                let next = tokio::select! {
                    _ = cancel.cancelled() => return Ok(()),
                    n = stream.next() => n,
                };
                let Some(bytes) = next else { break };
                let bytes = bytes.map_err(|e| ModelError::Request(e.to_string()))?;
                let samples = decoder.feed(&bytes);
                if !samples.is_empty() && audio.send(samples).await.is_err() {
                    return Ok(());
                }
            }
            if decoder.has_odd_byte() {
                return Err(ModelError::Protocol(
                    "speech stream ended inside a sample".into(),
                ));
            }
            Ok(())
        })
    }
}

/// Decodes a little-endian `s16` byte stream split at arbitrary byte boundaries.
#[derive(Clone, Debug, Default)]
pub struct PcmDecoder {
    carry: Option<u8>,
}

impl PcmDecoder {
    pub fn feed(&mut self, bytes: &[u8]) -> Vec<i16> {
        let mut out = Vec::with_capacity(bytes.len() / 2 + 1);
        let mut rest = bytes;
        if let Some(lo) = self.carry.take() {
            let Some((&hi, tail)) = rest.split_first() else {
                self.carry = Some(lo);
                return out;
            };
            out.push(i16::from_le_bytes([lo, hi]));
            rest = tail;
        }
        let (pairs, odd) = rest.as_chunks::<2>();
        self.carry = odd.first().copied();
        out.extend(pairs.iter().map(|p| i16::from_le_bytes(*p)));
        out
    }

    pub fn has_odd_byte(&self) -> bool {
        self.carry.is_some()
    }
}

/// A deterministic speech model for tests: a syllable-shaped tone, `ms_per_char` per character.
///
/// Text containing `fail_marker` fails after its audio, so failure paths can be tested.
#[derive(Clone, Debug)]
pub struct FakeSpeech {
    pub sample_rate: u32,
    pub ms_per_char: u32,
    /// Samples per streamed piece.
    pub piece: usize,
    /// Pause before each piece, to make synthesis observable in time.
    pub delay: Duration,
    pub fail_marker: Option<String>,
}

impl Default for FakeSpeech {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            ms_per_char: 10,
            piece: 800,
            delay: Duration::ZERO,
            fail_marker: None,
        }
    }
}

impl FakeSpeech {
    /// Samples produced for `text`.
    pub fn samples_for(&self, text: &str) -> usize {
        let ms = text.chars().count() as u64 * u64::from(self.ms_per_char);
        (ms * u64::from(self.sample_rate) / 1000) as usize
    }
}

impl SpeechModel for FakeSpeech {
    fn name(&self) -> &str {
        "fake-speech"
    }

    fn format(&self) -> SpeechFormat {
        SpeechFormat {
            sample_rate: self.sample_rate,
        }
    }

    fn synthesize(
        &self,
        request: SpeechRequest,
        audio: mpsc::Sender<Vec<i16>>,
        cancel: CancellationToken,
    ) -> BoxFuture<Result<(), ModelError>> {
        let total = self.samples_for(&request.text);
        let fail = self
            .fail_marker
            .as_deref()
            .is_some_and(|m| request.text.contains(m));
        let (piece, delay, rate) = (self.piece.max(1), self.delay, self.sample_rate);
        Box::pin(async move {
            let mut at = 0usize;
            while at < total {
                if !delay.is_zero() {
                    tokio::select! {
                        _ = cancel.cancelled() => return Ok(()),
                        _ = tokio::time::sleep(delay) => {}
                    }
                }
                if cancel.is_cancelled() {
                    return Ok(());
                }
                let n = piece.min(total - at);
                let samples = (at..at + n).map(|i| tone_sample(i, rate)).collect();
                if audio.send(samples).await.is_err() {
                    return Ok(());
                }
                at += n;
            }
            if fail {
                return Err(ModelError::Protocol("fake speech failure".into()));
            }
            Ok(())
        })
    }
}

/// A 220 Hz tone shaped into 120 ms syllables of varying loudness (about -20 dBFS peak), so the
/// fake sounds enough like speech for energy envelopes, VAD and echo cancellation to work on it.
fn tone_sample(i: usize, rate: u32) -> i16 {
    let t = i as f64 / f64::from(rate);
    let syllable = (rate as usize * 120 / 1000).max(1);
    let n = (i / syllable) as u64;
    // A fixed per-syllable level from a small hash: some syllables are pauses.
    let h = n.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 59;
    let level = if h < 6 { 0.0 } else { h as f64 / 31.0 };
    let phase = (i % syllable) as f64 / syllable as f64;
    let envelope = level * (std::f64::consts::PI * phase).sin();
    (3277.0 * envelope * (2.0 * std::f64::consts::PI * 220.0 * t).sin()) as i16
}
