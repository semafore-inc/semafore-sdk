//! Acoustic echo cancellation against the agent's own spoken output.
//!
//! When a client plays the agent's voice through a speaker, the microphone hears it again. Left
//! alone, that echo looks like the user talking: it barges in on the reply and reaches the
//! transcriber. The runtime knows what it sent, so it keeps that audio as a reference
//! ([`ReferenceBuffer`]) and removes its echo from the microphone stream ([`EchoCanceller`]).
//!
//! The canceller works in three stages, all on fixed frames so its output never depends on how
//! input is chunked:
//!
//! 1. **Delay search.** The time between sending audio and hearing its echo (network, playout
//!    buffer, room, capture) is unknown and much longer than an adaptive filter. Every few
//!    frames, the 10 ms energy envelopes of microphone and reference are correlated over lags up
//!    to `max_delay_ms`; a clear peak places the filter.
//! 2. **Adaptive filter.** A normalized LMS filter of `taps` samples around that delay models the
//!    echo path and subtracts its estimate. Adaptation pauses while the user talks over the echo
//!    (double talk): the microphone is then louder than the learned echo coupling allows.
//! 3. **Residual suppression.** While the reference plays and nobody talks over it, the
//!    remaining signal is attenuated, so leftover echo stays below speech detection. Before
//!    the delay is known, a frame counts as echo when the microphone is no louder than the
//!    loudest recent reference: the user can still barge in by speaking over the agent.
//!
//! Samples are mono `f32` in `-1.0..=1.0` at `sample_rate`.

use std::collections::VecDeque;

/// Tunables for [`EchoCanceller`].
#[derive(Clone, Debug)]
pub struct EchoConfig {
    pub sample_rate: u32,
    /// Samples per processing frame (10 ms at 16 kHz).
    pub frame: usize,
    /// Adaptive filter length in samples.
    pub taps: usize,
    /// Longest echo delay searched.
    pub max_delay_ms: u32,
    /// NLMS step size, `0 < step < 2`.
    pub step: f32,
    /// Frames of envelope correlated in the delay search.
    pub window_frames: usize,
    /// Frames between delay searches.
    pub estimate_every: usize,
    /// Correlation a delay peak needs to be trusted.
    pub min_correlation: f32,
    /// Gain applied to echo-dominated frames.
    pub suppress_gain: f32,
}

impl Default for EchoConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            frame: 160,
            taps: 512,
            max_delay_ms: 500,
            step: 0.5,
            window_frames: 100,
            estimate_every: 10,
            min_correlation: 0.75,
            suppress_gain: 0.03,
        }
    }
}

/// Counters describing what the canceller did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EchoStats {
    pub frames: u64,
    pub suppressed_frames: u64,
    pub double_talk_frames: u64,
    /// Times the delay estimate moved and the filter restarted.
    pub delay_changes: u64,
}

/// Reference audio placed on an absolute sample timeline, as stored non-overlapping segments.
///
/// Writes come in time order (each at or after the end of the last); [`ReferenceBuffer::clear_from`]
/// drops audio that will no longer play. Reads zero-fill time with no reference.
#[derive(Clone, Debug, Default)]
pub struct ReferenceBuffer {
    segments: VecDeque<(u64, Vec<f32>)>,
}

impl ReferenceBuffer {
    /// End of the last segment, if any.
    pub fn end(&self) -> Option<u64> {
        self.segments.back().map(|(s, v)| s + v.len() as u64)
    }

    /// Places `samples` starting at `start`. Audio already stored at or after `start` is
    /// replaced.
    pub fn write(&mut self, start: u64, samples: &[f32]) {
        if samples.is_empty() {
            return;
        }
        self.clear_from(start);
        match self.segments.back_mut() {
            Some((s, v)) if *s + v.len() as u64 == start => v.extend_from_slice(samples),
            _ => self.segments.push_back((start, samples.to_vec())),
        }
    }

    /// Drops reference audio at and after `index`.
    pub fn clear_from(&mut self, index: u64) {
        while let Some((s, v)) = self.segments.back_mut() {
            if *s >= index {
                self.segments.pop_back();
            } else {
                let keep = (index - *s) as usize;
                v.truncate(keep);
                break;
            }
        }
    }

    /// Forgets audio that ends at or before `index`.
    pub fn prune_before(&mut self, index: u64) {
        while self
            .segments
            .front()
            .is_some_and(|(s, v)| s + v.len() as u64 <= index)
        {
            self.segments.pop_front();
        }
    }

    /// Samples `from..from + len`, zero where there is no reference.
    pub fn read(&self, from: u64, len: usize) -> Vec<f32> {
        let mut out = vec![0.0; len];
        let to = from + len as u64;
        for (s, v) in &self.segments {
            let end = s + v.len() as u64;
            if end <= from {
                continue;
            }
            if *s >= to {
                break;
            }
            let a = from.max(*s);
            let b = to.min(end);
            let src = &v[(a - s) as usize..(b - s) as usize];
            out[(a - from) as usize..(b - from) as usize].copy_from_slice(src);
        }
        out
    }
}

/// Removes the echo of a reference signal from a microphone signal.
#[derive(Clone, Debug)]
pub struct EchoCanceller {
    cfg: EchoConfig,
    max_lag: usize,
    weights: Vec<f32>,
    /// Filter start: echo of reference sample `t - delay - j` is modelled by `weights[j]`.
    delay: Option<usize>,
    /// Recent reference, the newest frame last.
    refs: VecDeque<f32>,
    pending_mic: Vec<f32>,
    pending_ref: Vec<f32>,
    /// Frame energies in dB, newest last.
    mic_env: VecDeque<f32>,
    ref_env: VecDeque<f32>,
    /// Smoothed microphone and residual power over single-talk frames with reference present.
    mic_power: f32,
    residual_power: f32,
    converged: bool,
    /// Single-talk ratio of microphone power to the reference power over the filter span.
    coupling: f32,
    coupling_frames: u32,
    /// Frames double talk is still held after it was last detected.
    double_talk_hold: u32,
    stats: EchoStats,
}

/// Single-talk frames measured before double talk can be declared.
const COUPLING_WARMUP: u32 = 20;
/// Frames (10 ms each) double talk stays on after the microphone last exceeded the echo.
const DOUBLE_TALK_HANGOVER: u32 = 8;

const SILENT_DB: f32 = -100.0;
/// Reference frames quieter than this do not count as playing.
const ACTIVE_DB: f32 = -60.0;

impl EchoCanceller {
    pub fn new(cfg: EchoConfig) -> Self {
        let frame = cfg.frame.max(1);
        let taps = cfg.taps.max(1);
        let cfg = EchoConfig { frame, taps, ..cfg };
        let max_lag = (cfg.sample_rate as usize * cfg.max_delay_ms as usize) / 1000;
        Self {
            weights: vec![0.0; taps],
            max_lag,
            delay: None,
            refs: VecDeque::new(),
            pending_mic: Vec::new(),
            pending_ref: Vec::new(),
            mic_env: VecDeque::new(),
            ref_env: VecDeque::new(),
            mic_power: 0.0,
            residual_power: 0.0,
            converged: false,
            coupling: 0.0,
            coupling_frames: 0,
            double_talk_hold: 0,
            stats: EchoStats::default(),
            cfg,
        }
    }

    /// Current filter start in samples, once a delay was found.
    pub fn delay_samples(&self) -> Option<usize> {
        self.delay
    }

    /// Whether the filter removes the echo well (about 10 dB or more).
    pub fn converged(&self) -> bool {
        self.converged
    }

    pub fn stats(&self) -> &EchoStats {
        &self.stats
    }

    /// Processes microphone samples with the reference that was playing at the same instants:
    /// `reference[k]` is the reference at the time of `mic[k]`, before any echo delay. A
    /// shorter `reference` is padded with silence. Returns cleaned samples whole frames at a
    /// time; the remainder is held for the next call.
    pub fn process(&mut self, mic: &[f32], reference: &[f32]) -> Vec<f32> {
        self.pending_mic.extend_from_slice(mic);
        self.pending_ref
            .extend_from_slice(&reference[..reference.len().min(mic.len())]);
        self.pending_ref.resize(self.pending_mic.len(), 0.0);
        let mut out = Vec::with_capacity(self.pending_mic.len());
        while self.pending_mic.len() >= self.cfg.frame {
            out.extend(self.frame());
        }
        out
    }

    fn frame(&mut self) -> Vec<f32> {
        let n = self.cfg.frame;
        let mic: Vec<f32> = self.pending_mic.drain(..n).collect();
        let reference: Vec<f32> = self.pending_ref.drain(..n).collect();
        self.refs.extend(&reference);
        let keep = self.max_lag + self.cfg.taps + n;
        let excess = self.refs.len().saturating_sub(keep);
        self.refs.drain(..excess);
        self.stats.frames += 1;

        self.push_envelopes(&mic, &reference);
        if self
            .stats
            .frames
            .is_multiple_of(self.cfg.estimate_every.max(1) as u64)
        {
            self.estimate_delay();
        }

        let residual = self.filter(&mic);
        let mic_e = mean_square(&mic);
        let res_e = mean_square(&residual);
        let playing = self.recent_reference_db() > ACTIVE_DB;

        // Double talk: the microphone is much louder than the echo path lets the reference
        // through. This compares against the reference, not the residual, so it works whether or
        // not the filter is good yet and cannot lock adaptation off.
        let span = self.span_reference_power();
        let detected = self.coupling_frames >= COUPLING_WARMUP
            && db(mic_e) > ACTIVE_DB
            && mic_e > 4.0 * self.coupling * span;
        // Hold the decision briefly: the fading end of a user's syllable falls under the
        // threshold, and adapting on it would pull the filter toward the user's voice.
        if detected {
            self.double_talk_hold = DOUBLE_TALK_HANGOVER;
        }
        let double_talk = detected || self.double_talk_hold > 0;
        if !detected {
            self.double_talk_hold = self.double_talk_hold.saturating_sub(1);
        }
        if double_talk {
            self.stats.double_talk_frames += 1;
        } else if self.delay.is_some() && playing {
            self.adapt(&mic);
            self.mic_power = 0.9 * self.mic_power + 0.1 * mic_e;
            self.residual_power = 0.9 * self.residual_power + 0.1 * res_e;
            self.converged = db(self.mic_power) - db(self.residual_power) > 10.0;
            if db(span) > ACTIVE_DB {
                // Rise moderately and fall slowly: fast enough to learn the room, too slow for a
                // user's speech onset (just under the threshold) to drag the coupling up with it.
                let ratio = mic_e / span;
                let rate = if ratio > self.coupling { 0.2 } else { 0.02 };
                self.coupling += rate * (ratio - self.coupling);
                self.coupling_frames += 1;
            }
        }

        // Once the filter works, a playing reference without double talk means the residual is
        // echo. Before that, the microphone must be louder than the loudest recent reference.
        let echo_dominated = playing
            && if self.converged {
                !double_talk
            } else {
                mic_e <= from_db(self.recent_reference_db())
            };
        if echo_dominated {
            self.stats.suppressed_frames += 1;
            residual
                .into_iter()
                .map(|s| s * self.cfg.suppress_gain)
                .collect()
        } else {
            residual
        }
    }

    fn push_envelopes(&mut self, mic: &[f32], reference: &[f32]) {
        let cap = self.cfg.window_frames + self.max_lag / self.cfg.frame + 1;
        self.mic_env.push_back(db(mean_square(mic)));
        self.ref_env.push_back(db(mean_square(reference)));
        while self.mic_env.len() > cap {
            self.mic_env.pop_front();
        }
        while self.ref_env.len() > cap {
            self.ref_env.pop_front();
        }
    }

    /// Loudest reference frame power over the span the filter covers.
    fn span_reference_power(&self) -> f32 {
        let Some(delay) = self.delay else { return 0.0 };
        let first = delay / self.cfg.frame;
        let last = (delay + self.cfg.taps) / self.cfg.frame + 1;
        let loudest = self
            .ref_env
            .iter()
            .rev()
            .skip(first)
            .take(last - first + 1)
            .copied()
            .fold(SILENT_DB, f32::max);
        from_db(loudest)
    }

    /// Loudest reference frame within the echo delay range, in dB.
    fn recent_reference_db(&self) -> f32 {
        let lag_frames = self.max_lag / self.cfg.frame + 1;
        self.ref_env
            .iter()
            .rev()
            .take(lag_frames)
            .copied()
            .fold(SILENT_DB, f32::max)
    }

    /// Reference sample feeding tap `j` for sample `i` of the newest frame.
    fn tap(refs: &[f32], zero: usize, delay: usize, j: usize) -> f32 {
        zero.checked_sub(delay + j).map_or(0.0, |k| refs[k])
    }

    /// Residual of the newest frame with the current weights.
    fn filter(&mut self, mic: &[f32]) -> Vec<f32> {
        let Some(delay) = self.delay else {
            return mic.to_vec();
        };
        let n = mic.len();
        let refs = self.refs.make_contiguous();
        let base = refs.len() - n;
        let mut residual = Vec::with_capacity(n);
        for (i, &d) in mic.iter().enumerate() {
            let y: f32 = (0..self.weights.len())
                .map(|j| self.weights[j] * Self::tap(refs, base + i, delay, j))
                .sum();
            residual.push(d - y);
        }
        residual
    }

    /// One NLMS pass over the newest frame.
    fn adapt(&mut self, mic: &[f32]) {
        let Some(delay) = self.delay else { return };
        let n = mic.len();
        let taps = self.weights.len();
        let eps = taps as f32 * 1e-6;
        let refs = self.refs.make_contiguous();
        let base = refs.len() - n;
        let mut x = vec![0.0f32; taps];
        for (i, &d) in mic.iter().enumerate() {
            for (j, xj) in x.iter_mut().enumerate() {
                *xj = Self::tap(refs, base + i, delay, j);
            }
            let power: f32 = x.iter().map(|v| v * v).sum();
            if power < eps {
                continue;
            }
            let y: f32 = self.weights.iter().zip(&x).map(|(w, v)| w * v).sum();
            let g = self.cfg.step * (d - y) / (power + eps);
            for (w, v) in self.weights.iter_mut().zip(&x) {
                *w += g * v;
            }
        }
    }

    /// Correlates the envelopes over every lag and moves the filter to a clear peak.
    fn estimate_delay(&mut self) {
        let w = self.cfg.window_frames;
        if self.mic_env.len() < w {
            return;
        }
        let max_frames = (self.max_lag / self.cfg.frame).min(self.ref_env.len().saturating_sub(w));
        let mic: Vec<f32> = self
            .mic_env
            .iter()
            .skip(self.mic_env.len() - w)
            .copied()
            .collect();
        let refs: Vec<f32> = self.ref_env.iter().copied().collect();
        let mut best: Option<(usize, f32)> = None;
        for lag in 0..=max_frames {
            let end = refs.len() - lag;
            let window = &refs[end - w..end];
            if spread_db(window) < 3.0 {
                continue;
            }
            let c = pearson(&mic, window);
            if best.is_none_or(|(_, b)| c > b) {
                best = Some((lag, c));
            }
        }
        let Some((lag, corr)) = best else { return };
        if corr < self.cfg.min_correlation {
            return;
        }
        // The envelope peak is accurate to a frame or two. Keep a working filter while the peak
        // stays well inside the span it covers; move (and restart) only when it leaves.
        let center = lag * self.cfg.frame;
        let start = center.saturating_sub(self.cfg.taps / 2);
        let taps = self.cfg.taps;
        let moved = self
            .delay
            .is_none_or(|d| center < d + taps / 8 || center + taps / 4 > d + taps);
        if moved {
            self.delay = Some(start);
            self.weights.iter_mut().for_each(|w| *w = 0.0);
            self.converged = false;
            self.mic_power = 0.0;
            self.residual_power = 0.0;
            self.coupling = 0.0;
            self.coupling_frames = 0;
            self.stats.delay_changes += 1;
        }
    }
}

fn mean_square(x: &[f32]) -> f32 {
    if x.is_empty() {
        return 0.0;
    }
    x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32
}

fn db(power: f32) -> f32 {
    if power <= 1e-10 {
        SILENT_DB
    } else {
        10.0 * power.log10()
    }
}

fn from_db(level: f32) -> f32 {
    10f32.powf(level / 10.0)
}

/// Standard deviation of a dB series: how much the envelope moves.
fn spread_db(x: &[f32]) -> f32 {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    (x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n).sqrt()
}

fn pearson(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len() as f32;
    let ma = a.iter().sum::<f32>() / n;
    let mb = b.iter().sum::<f32>() / n;
    let (mut ab, mut aa, mut bb) = (0.0f32, 0.0f32, 0.0f32);
    for (x, y) in a.iter().zip(b) {
        let (dx, dy) = (x - ma, y - mb);
        ab += dx * dy;
        aa += dx * dx;
        bb += dy * dy;
    }
    if aa <= 0.0 || bb <= 0.0 {
        return 0.0;
    }
    ab / (aa.sqrt() * bb.sqrt())
}
