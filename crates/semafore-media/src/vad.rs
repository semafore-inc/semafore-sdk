//! Voice activity detection.
//!
//! A [`Vad`] scores fixed-size mono frames with a speech probability. [`EnergyVad`] is a
//! dependency-free detector that tracks the noise floor by minimum statistics; a Silero model (S2, through `ort`)
//! implements the same trait. [`VadFramer`] cuts arbitrary chunks into the frames a detector
//! expects and stamps each with its stream position.

/// Scores mono audio frames of a fixed size.
pub trait Vad: Send {
    /// Sample rate of the frames this detector expects.
    fn sample_rate(&self) -> u32;
    /// Samples per frame.
    fn frame_len(&self) -> usize;
    /// Probability in `[0, 1]` that the frame contains speech. `frame.len() == frame_len()`.
    fn speech_probability(&mut self, frame: &[f32]) -> f32;
    /// Forgets stream state, for example after a track restarts.
    fn reset(&mut self);
}

impl<V: Vad + ?Sized> Vad for Box<V> {
    fn sample_rate(&self) -> u32 {
        (**self).sample_rate()
    }

    fn frame_len(&self) -> usize {
        (**self).frame_len()
    }

    fn speech_probability(&mut self, frame: &[f32]) -> f32 {
        (**self).speech_probability(frame)
    }

    fn reset(&mut self) {
        (**self).reset();
    }
}

/// Tunables for [`EnergyVad`].
#[derive(Clone, Debug, PartialEq)]
pub struct EnergyVadConfig {
    pub sample_rate: u32,
    pub frame_ms: u32,
    /// Level above the noise floor, in dB, that scores 0.5.
    pub margin_db: f32,
    /// dB per unit of the logistic slope: smaller is a harder decision.
    pub softness_db: f32,
    /// Lowest floor considered, in dBFS. Digital silence never drags the floor below it.
    pub min_floor_db: f32,
    /// Highest floor allowed, in dBFS, so loud speech is detected even before a pause.
    pub max_floor_db: f32,
    /// Frames of history the floor is the minimum of (minimum statistics).
    pub floor_window_frames: usize,
}

impl Default for EnergyVadConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            frame_ms: 20,
            margin_db: 12.0,
            softness_db: 2.0,
            min_floor_db: -65.0,
            max_floor_db: -38.0,
            floor_window_frames: 75,
        }
    }
}

/// Speech probability from frame energy relative to a noise floor.
///
/// The floor is the quietest frame level over the last `floor_window_frames` frames, clamped
/// to `[min_floor_db, max_floor_db]`. Speech has pauses, so the minimum tracks steady background
/// noise and follows it up or down within one window. Speech that never pauses for a whole
/// window and is quieter than `max_floor_db + margin_db` can be absorbed into the floor; a
/// model-based detector (Silero) behind the same trait does not have this limit.
#[derive(Clone, Debug)]
pub struct EnergyVad {
    cfg: EnergyVadConfig,
    levels: std::collections::VecDeque<f32>,
    frame_len: usize,
}

impl EnergyVad {
    pub fn new(cfg: EnergyVadConfig) -> Self {
        assert!(
            cfg.sample_rate > 0 && cfg.frame_ms > 0,
            "frame size must be positive"
        );
        assert!(cfg.floor_window_frames > 0, "floor window must be positive");
        assert!(
            cfg.min_floor_db <= cfg.max_floor_db,
            "floor bounds are inverted"
        );
        let frame_len = (cfg.sample_rate as usize * cfg.frame_ms as usize) / 1000;
        Self {
            levels: std::collections::VecDeque::with_capacity(cfg.floor_window_frames),
            frame_len: frame_len.max(1),
            cfg,
        }
    }

    /// The current noise floor in dBFS.
    pub fn noise_floor_db(&self) -> f32 {
        let min = self.levels.iter().copied().fold(f32::INFINITY, f32::min);
        if min.is_finite() {
            min.clamp(self.cfg.min_floor_db, self.cfg.max_floor_db)
        } else {
            self.cfg.min_floor_db
        }
    }
}

impl Default for EnergyVad {
    fn default() -> Self {
        Self::new(EnergyVadConfig::default())
    }
}

/// Root-mean-square level in dBFS (`-inf` is reported as -120).
pub fn rms_db(frame: &[f32]) -> f32 {
    if frame.is_empty() {
        return -120.0;
    }
    let mean_square = frame.iter().map(|s| s * s).sum::<f32>() / frame.len() as f32;
    if mean_square <= 1e-12 {
        return -120.0;
    }
    10.0 * mean_square.log10()
}

impl Vad for EnergyVad {
    fn sample_rate(&self) -> u32 {
        self.cfg.sample_rate
    }

    fn frame_len(&self) -> usize {
        self.frame_len
    }

    fn speech_probability(&mut self, frame: &[f32]) -> f32 {
        let level = rms_db(frame);
        if self.levels.len() == self.cfg.floor_window_frames {
            self.levels.pop_front();
        }
        self.levels.push_back(level);
        let above = level - self.noise_floor_db() - self.cfg.margin_db;
        1.0 / (1.0 + (-above / self.cfg.softness_db).exp())
    }

    fn reset(&mut self) {
        self.levels.clear();
    }
}

/// One scored frame and where it sits in the stream.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scored {
    /// Index of the frame's first sample in the stream.
    pub start_sample: u64,
    pub samples: usize,
    pub probability: f32,
}

/// Feeds a [`Vad`] whole frames from chunks of any size.
pub struct VadFramer<V: Vad> {
    vad: V,
    pending: Vec<f32>,
    next_sample: u64,
}

impl<V: Vad> VadFramer<V> {
    pub fn new(vad: V) -> Self {
        let cap = vad.frame_len();
        Self {
            vad,
            pending: Vec::with_capacity(cap),
            next_sample: 0,
        }
    }

    pub fn vad(&self) -> &V {
        &self.vad
    }

    /// Scores every whole frame now available. A partial frame waits for more input.
    pub fn push(&mut self, mono: &[f32]) -> Vec<Scored> {
        let n = self.vad.frame_len();
        let mut out = Vec::new();
        let mut rest = mono;
        while !rest.is_empty() {
            let take = (n - self.pending.len()).min(rest.len());
            self.pending.extend_from_slice(&rest[..take]);
            rest = &rest[take..];
            if self.pending.len() == n {
                let probability = self.vad.speech_probability(&self.pending).clamp(0.0, 1.0);
                out.push(Scored {
                    start_sample: self.next_sample,
                    samples: n,
                    probability,
                });
                self.next_sample += n as u64;
                self.pending.clear();
            }
        }
        out
    }

    /// Drops buffered samples and detector state, keeping the stream position.
    pub fn reset(&mut self) {
        self.next_sample += self.pending.len() as u64;
        self.pending.clear();
        self.vad.reset();
    }
}
