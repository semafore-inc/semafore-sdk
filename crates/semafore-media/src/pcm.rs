//! Interleaved signed 16-bit little-endian PCM.

use std::sync::Arc;

/// Sample rate and channel count of a PCM stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AudioFormat {
    pub sample_rate: u32,
    pub channels: u16,
}

impl AudioFormat {
    /// Mono at `sample_rate` Hz.
    pub const fn mono(sample_rate: u32) -> Self {
        Self {
            sample_rate,
            channels: 1,
        }
    }

    fn validate(self) -> Result<(), PcmError> {
        if self.sample_rate == 0 {
            return Err(PcmError::ZeroSampleRate);
        }
        if self.channels == 0 {
            return Err(PcmError::ZeroChannels);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PcmError {
    #[error("sample rate must be positive")]
    ZeroSampleRate,
    #[error("channel count must be positive")]
    ZeroChannels,
    #[error("{len} bytes is not a whole number of {channels}-channel 16-bit frames")]
    Misaligned { len: usize, channels: u16 },
}

/// One chunk of interleaved PCM. Cloning shares the samples.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioFrame {
    pub format: AudioFormat,
    samples: Arc<[i16]>,
}

impl AudioFrame {
    /// Wraps interleaved samples. The length must be a multiple of the channel count.
    pub fn new(format: AudioFormat, samples: impl Into<Arc<[i16]>>) -> Result<Self, PcmError> {
        format.validate()?;
        let samples = samples.into();
        if samples.len() % usize::from(format.channels) != 0 {
            return Err(PcmError::Misaligned {
                len: samples.len() * 2,
                channels: format.channels,
            });
        }
        Ok(Self { format, samples })
    }

    /// Decodes `s16le` bytes, as sent on a binary audio track.
    pub fn decode_s16le(format: AudioFormat, bytes: &[u8]) -> Result<Self, PcmError> {
        format.validate()?;
        let frame_bytes = 2 * usize::from(format.channels);
        if !bytes.len().is_multiple_of(frame_bytes) {
            return Err(PcmError::Misaligned {
                len: bytes.len(),
                channels: format.channels,
            });
        }
        let samples: Vec<i16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        Ok(Self {
            format,
            samples: samples.into(),
        })
    }

    /// Encodes as `s16le` bytes.
    pub fn encode_s16le(&self) -> Vec<u8> {
        self.samples.iter().flat_map(|s| s.to_le_bytes()).collect()
    }

    /// Interleaved samples.
    pub fn samples(&self) -> &[i16] {
        &self.samples
    }

    /// Samples per channel.
    pub fn frames(&self) -> usize {
        self.samples.len() / usize::from(self.format.channels)
    }

    /// Duration in microseconds, rounded down.
    pub fn duration_us(&self) -> u64 {
        self.frames() as u64 * 1_000_000 / u64::from(self.format.sample_rate)
    }

    /// Averages the channels into mono samples in `[-1.0, 1.0)`.
    pub fn to_mono_f32(&self) -> Vec<f32> {
        let channels = usize::from(self.format.channels);
        self.samples
            .chunks_exact(channels)
            .map(|f| f.iter().map(|&s| f32::from(s)).sum::<f32>() / (channels as f32 * 32768.0))
            .collect()
    }
}

/// Converts `[-1.0, 1.0]` samples to 16-bit PCM, clamping out-of-range values.
pub fn f32_to_i16(samples: &[f32]) -> Vec<i16> {
    samples
        .iter()
        .map(|&s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i16)
        .collect()
}
