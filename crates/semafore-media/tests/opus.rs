#![cfg(feature = "opus")]

use proptest::prelude::*;
use semafore_media::opus::{OpusDecoder, OpusEncoder, OpusError};
use semafore_media::pcm::AudioFormat;

const MONO_16K: AudioFormat = AudioFormat {
    sample_rate: 16_000,
    channels: 1,
};

/// A voice-band test signal: two tones with a slow amplitude swell.
fn voice(rate: u32, channels: u16, ms: u32) -> Vec<i16> {
    let n = (rate * ms / 1000) as usize;
    let mut out = Vec::with_capacity(n * usize::from(channels));
    for i in 0..n {
        let t = i as f32 / rate as f32;
        let swell = 0.5 + 0.4 * (2.0 * std::f32::consts::PI * 3.0 * t).sin();
        let s = swell
            * (0.6 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                + 0.3 * (2.0 * std::f32::consts::PI * 660.0 * t).sin());
        for c in 0..channels {
            // A slightly different right channel, so stereo is really stereo.
            let v = if c == 0 { s } else { 0.8 * s };
            out.push((v * 12_000.0) as i16);
        }
    }
    out
}

fn energy(x: &[i16]) -> f64 {
    x.iter().map(|&s| f64::from(s) * f64::from(s)).sum::<f64>() / x.len().max(1) as f64
}

/// Best normalized correlation of `b` against `a` over codec delays up to `max_lag`.
fn best_correlation(a: &[i16], b: &[i16], max_lag: usize) -> f64 {
    (0..max_lag)
        .map(|lag| {
            let n = a.len().min(b.len().saturating_sub(lag));
            let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
            for i in 0..n {
                let (x, y) = (f64::from(a[i]), f64::from(b[i + lag]));
                ab += x * y;
                aa += x * x;
                bb += y * y;
            }
            ab / (aa * bb).sqrt().max(1e-9)
        })
        .fold(f64::MIN, f64::max)
}

fn round_trip(format: AudioFormat, frame_ms: u32, ms: u32) -> (Vec<i16>, Vec<i16>, usize) {
    let input = voice(format.sample_rate, format.channels, ms);
    let mut enc = OpusEncoder::new(format, frame_ms).unwrap();
    let mut packets = enc.push(&input).unwrap();
    packets.extend(enc.flush().unwrap());
    let mut dec = OpusDecoder::new(format).unwrap();
    let mut out = Vec::new();
    for p in &packets {
        assert!(!p.is_empty() && p.len() <= 1_500);
        out.extend_from_slice(dec.decode(p).unwrap().samples());
    }
    (input, out, packets.len())
}

#[test]
fn speech_survives_a_round_trip() {
    let (input, out, packets) = round_trip(MONO_16K, 20, 1_000);
    assert_eq!(packets, 50);
    assert_eq!(out.len(), input.len());
    // Opus delays its output by a few milliseconds of lookahead.
    let corr = best_correlation(&input, &out, 16 * 20);
    assert!(corr > 0.9, "correlation {corr:.3}");
    let ratio = 10.0 * (energy(&out) / energy(&input)).log10();
    assert!(ratio.abs() < 3.0, "level changed by {ratio:.1} dB");
}

#[test]
fn stereo_48k_with_40ms_packets_keeps_its_length() {
    let format = AudioFormat {
        sample_rate: 48_000,
        channels: 2,
    };
    let (input, out, packets) = round_trip(format, 40, 1_000);
    assert_eq!(packets, 25);
    assert_eq!(out.len(), input.len());
    let left: Vec<i16> = out.iter().step_by(2).copied().collect();
    let left_in: Vec<i16> = input.iter().step_by(2).copied().collect();
    assert!(best_correlation(&left_in, &left, 48 * 20) > 0.9);
}

#[test]
fn flush_pads_the_tail_to_a_whole_packet() {
    let mut enc = OpusEncoder::new(MONO_16K, 20).unwrap();
    assert_eq!(enc.frame_samples(), 320);
    let packets = enc.push(&voice(16_000, 1, 25)).unwrap();
    assert_eq!(packets.len(), 1);
    assert_eq!(enc.pending(), 80);
    let tail = enc.flush().unwrap().expect("a padded packet");
    assert_eq!(enc.pending(), 0);
    assert_eq!(enc.flush().unwrap(), None);
    let mut dec = OpusDecoder::new(MONO_16K).unwrap();
    dec.decode(&packets[0]).unwrap();
    assert_eq!(dec.decode(&tail).unwrap().frames(), 320);
}

#[test]
fn lost_packets_are_concealed_at_the_last_packet_length() {
    let mut enc = OpusEncoder::new(MONO_16K, 40).unwrap();
    let packets = enc.push(&voice(16_000, 1, 200)).unwrap();
    let mut dec = OpusDecoder::new(MONO_16K).unwrap();
    // Before any packet, concealment assumes 20 ms.
    assert_eq!(dec.conceal().unwrap().frames(), 320);
    dec.decode(&packets[0]).unwrap();
    dec.decode(&packets[1]).unwrap();
    let hidden = dec.conceal().unwrap();
    assert_eq!(hidden.frames(), 640);
    // Concealment continues the voice rather than going silent.
    assert!(energy(hidden.samples()) > 0.0);
    assert_eq!(dec.decode(&packets[3]).unwrap().frames(), 640);
}

#[test]
fn bad_formats_and_packets_are_rejected() {
    let bad_rate = AudioFormat {
        sample_rate: 44_100,
        channels: 1,
    };
    assert_eq!(
        OpusDecoder::new(bad_rate).unwrap_err(),
        OpusError::Rate(44_100)
    );
    let bad_channels = AudioFormat {
        sample_rate: 16_000,
        channels: 3,
    };
    assert_eq!(
        OpusEncoder::new(bad_channels, 20).unwrap_err(),
        OpusError::Channels(3)
    );
    assert_eq!(
        OpusEncoder::new(MONO_16K, 30).unwrap_err(),
        OpusError::FrameMs(30)
    );
    let mut dec = OpusDecoder::new(MONO_16K).unwrap();
    assert!(matches!(dec.decode(&[]), Err(OpusError::Packet(_))));
    // A packet whose table of contents claims more frames than it holds.
    assert!(matches!(
        dec.decode(&[0xFF, 0xFF]),
        Err(OpusError::Packet(_))
    ));
    // The decoder still works afterwards.
    let mut enc = OpusEncoder::new(MONO_16K, 20).unwrap();
    let p = enc.push(&voice(16_000, 1, 20)).unwrap();
    assert_eq!(dec.decode(&p[0]).unwrap().frames(), 320);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]
    /// Packets do not depend on how the input was chunked.
    #[test]
    fn encoding_never_depends_on_chunking(cuts in prop::collection::vec(1usize..900, 1..30)) {
        let input = voice(16_000, 1, 300);
        let mut whole = OpusEncoder::new(MONO_16K, 20).unwrap();
        let expected = whole.push(&input).unwrap();
        let mut split = OpusEncoder::new(MONO_16K, 20).unwrap();
        let mut got = Vec::new();
        let mut at = 0;
        for c in cuts.iter().cycle() {
            if at >= input.len() { break; }
            let end = (at + c).min(input.len());
            got.extend(split.push(&input[at..end]).unwrap());
            at = end;
        }
        prop_assert_eq!(got, expected);
    }
}
