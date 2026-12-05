//! Streaming linear-interpolation resampler for mono `f32` audio.
//!
//! Position is tracked as an exact rational (`numerator / to_rate` input samples), so splitting
//! the input into chunks of any size yields exactly the same output as one call. Linear
//! interpolation suits speech analysis (VAD, turn detection) and model input at 16 or 24 kHz.
//! It does not band-limit, so downsampling content above the target Nyquist aliases; callers
//! that need playback quality should use a windowed-sinc resampler behind the same API.

/// Resamples one mono stream from `from_rate` to `to_rate`.
#[derive(Clone, Debug)]
pub struct Resampler {
    /// Input samples advanced per output sample, in units of `1 / to`.
    from: i64,
    to: i64,
    /// Position of the next output sample, in units of `1 / to` input samples, relative to the
    /// first sample of the next chunk. It is in `[-to, 0)` when `last` holds the sample before.
    pos: i64,
    last: Option<f32>,
}

impl Resampler {
    /// Panics if either rate is zero.
    pub fn new(from_rate: u32, to_rate: u32) -> Self {
        assert!(
            from_rate > 0 && to_rate > 0,
            "sample rates must be positive"
        );
        let g = gcd(from_rate, to_rate);
        Self {
            from: i64::from(from_rate / g),
            to: i64::from(to_rate / g),
            pos: 0,
            last: None,
        }
    }

    /// True when input passes through unchanged.
    pub fn is_identity(&self) -> bool {
        self.from == self.to
    }

    /// Resamples the next chunk of the stream.
    pub fn process(&mut self, input: &[f32]) -> Vec<f32> {
        if input.is_empty() {
            return Vec::new();
        }
        if self.is_identity() {
            return input.to_vec();
        }
        let len = input.len() as i64;
        let mut out = Vec::with_capacity((input.len() as i64 * self.to / self.from + 2) as usize);
        // Output sample at position p needs input[floor(p)] and input[floor(p) + 1].
        while self.pos < (len - 1) * self.to {
            let index = self.pos.div_euclid(self.to);
            let frac = self.pos.rem_euclid(self.to) as f32 / self.to as f32;
            let a = if index < 0 {
                self.last.unwrap_or(input[0])
            } else {
                input[index as usize]
            };
            let b = input[(index + 1) as usize];
            out.push(a + (b - a) * frac);
            self.pos += self.from;
        }
        self.pos -= len * self.to;
        self.last = input.last().copied();
        out
    }
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}
