use proptest::prelude::*;
use semafore_media::jitter::{JitterBuffer, PushOutcome, Released};
use semafore_media::pcm::{AudioFormat, AudioFrame, PcmError, f32_to_i16};
use semafore_media::resample::Resampler;
use semafore_media::turn::{EndReason, TurnConfig, TurnDetector, TurnEvent};
use semafore_media::vad::{EnergyVad, Vad, VadFramer, rms_db};

// ---- PCM ----------------------------------------------------------------------------------

#[test]
fn s16le_round_trips_and_downmixes() {
    let fmt = AudioFormat {
        sample_rate: 48_000,
        channels: 2,
    };
    let frame = AudioFrame::new(fmt, vec![16384i16, -16384, 32767, 32767]).unwrap();
    let bytes = frame.encode_s16le();
    assert_eq!(AudioFrame::decode_s16le(fmt, &bytes).unwrap(), frame);
    assert_eq!(frame.frames(), 2);
    let mono = frame.to_mono_f32();
    assert_eq!(mono[0], 0.0);
    assert!((mono[1] - 32767.0 / 32768.0).abs() < 1e-6);
}

#[test]
fn malformed_pcm_is_refused() {
    let stereo = AudioFormat {
        sample_rate: 16_000,
        channels: 2,
    };
    assert_eq!(
        AudioFrame::decode_s16le(stereo, &[0; 6]),
        Err(PcmError::Misaligned {
            len: 6,
            channels: 2
        })
    );
    assert_eq!(
        AudioFrame::decode_s16le(AudioFormat::mono(0), &[0; 2]),
        Err(PcmError::ZeroSampleRate)
    );
    assert!(AudioFrame::new(stereo, vec![1i16, 2, 3]).is_err());
}

#[test]
fn duration_follows_sample_count() {
    let frame = AudioFrame::new(AudioFormat::mono(16_000), vec![0i16; 320]).unwrap();
    assert_eq!(frame.duration_us(), 20_000);
}

// ---- resampling ---------------------------------------------------------------------------

fn tone(rate: u32, hz: f32, seconds: f32) -> Vec<f32> {
    let n = (rate as f32 * seconds) as usize;
    (0..n)
        .map(|i| 0.5 * (2.0 * std::f32::consts::PI * hz * i as f32 / rate as f32).sin())
        .collect()
}

#[test]
fn resampling_keeps_length_ratio_and_tone() {
    let input = tone(48_000, 440.0, 1.0);
    let out = Resampler::new(48_000, 16_000).process(&input);
    assert!((out.len() as i64 - 16_000).abs() <= 1, "len {}", out.len());
    let expected = tone(16_000, 440.0, 1.0);
    let err = out
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(err < 1e-3, "max error {err}");

    let up = Resampler::new(16_000, 24_000).process(&tone(16_000, 300.0, 0.5));
    assert!((up.len() as i64 - 12_000).abs() <= 2, "len {}", up.len());
}

#[test]
fn identity_resampler_passes_through() {
    let input = tone(16_000, 200.0, 0.01);
    assert_eq!(Resampler::new(16_000, 16_000).process(&input), input);
}

proptest! {
    #[test]
    fn resampling_does_not_depend_on_chunking(
        from in prop::sample::select(vec![8_000u32, 16_000, 22_050, 24_000, 44_100, 48_000]),
        to in prop::sample::select(vec![8_000u32, 16_000, 24_000, 48_000]),
        input in prop::collection::vec(-1.0f32..1.0, 1..2_000),
        cuts in prop::collection::vec(1usize..300, 1..20),
    ) {
        let whole = Resampler::new(from, to).process(&input);
        let mut r = Resampler::new(from, to);
        let mut chunked = Vec::new();
        let mut rest = &input[..];
        for c in cuts.iter().cycle() {
            if rest.is_empty() { break; }
            let n = (*c).min(rest.len());
            chunked.extend(r.process(&rest[..n]));
            rest = &rest[n..];
        }
        prop_assert_eq!(whole, chunked);
    }
}

// ---- VAD ----------------------------------------------------------------------------------

#[test]
fn energy_vad_learns_noise_and_detects_a_talker() {
    let mut framer = VadFramer::new(EnergyVad::default());
    // 1 s of steady low noise (about -50 dBFS), then 0.5 s of a loud voiced tone.
    let noise: Vec<f32> = (0..16_000)
        .map(|i| 0.0045 * (((i * 7919) % 97) as f32 / 48.0 - 1.0))
        .collect();
    let noise_scores = framer.push(&noise);
    let voice = tone(16_000, 180.0, 0.5);
    let voice_scores = framer.push(&voice);
    assert_eq!(noise_scores.len(), 50);
    assert_eq!(voice_scores.len(), 25);
    assert!(noise_scores[10..].iter().all(|s| s.probability < 0.1));
    assert!(voice_scores.iter().all(|s| s.probability > 0.9));
    assert_eq!(voice_scores[0].start_sample, 16_000);
    let floor = framer.vad().noise_floor_db();
    assert!(floor > -60.0 && floor < -40.0, "floor {floor}");
}

#[test]
fn framer_waits_for_whole_frames_across_chunks() {
    let mut framer = VadFramer::new(EnergyVad::default());
    assert!(framer.push(&[0.0; 100]).is_empty());
    assert!(framer.push(&[0.0; 200]).is_empty());
    let scored = framer.push(&[0.0; 400]);
    assert_eq!(scored.len(), 2);
    assert_eq!(scored[1].start_sample, 320);
}

#[test]
fn silence_scores_near_zero_and_level_is_finite() {
    let mut vad = EnergyVad::default();
    assert_eq!(rms_db(&[0.0; 320]), -120.0);
    assert!(vad.speech_probability(&[0.0; 320]) < 0.01);
}

// ---- turn detection -----------------------------------------------------------------------

const FRAME_US: u64 = 20_000;

fn run(det: &mut TurnDetector, probs: &[f32]) -> Vec<TurnEvent> {
    probs.iter().flat_map(|&p| det.push(p, FRAME_US)).collect()
}

fn frames(p: f32, ms: u64) -> Vec<f32> {
    vec![p; (ms * 1000 / FRAME_US) as usize]
}

#[test]
fn turn_starts_after_min_speech_and_ends_after_silence() {
    let mut det = TurnDetector::default();
    let mut probs = frames(0.0, 200);
    probs.extend(frames(0.9, 1_000));
    probs.extend(frames(0.0, 800));
    let events = run(&mut det, &probs);
    assert_eq!(
        events,
        vec![
            TurnEvent::SpeechStarted { at_us: 200_000 },
            TurnEvent::SpeechEnded {
                start_us: 200_000,
                end_us: 1_200_000,
                reason: EndReason::Silence
            },
        ]
    );
}

#[test]
fn short_blips_and_short_pauses_do_not_split_turns() {
    let mut det = TurnDetector::default();
    let mut probs = frames(0.9, 60); // too short to start
    probs.extend(frames(0.0, 200));
    probs.extend(frames(0.9, 400));
    probs.extend(frames(0.5, 300)); // between thresholds: keeps speaking
    probs.extend(frames(0.0, 400)); // pause shorter than end_silence
    probs.extend(frames(0.9, 200));
    probs.extend(frames(0.0, 700));
    let events = run(&mut det, &probs);
    let starts = events
        .iter()
        .filter(|e| matches!(e, TurnEvent::SpeechStarted { .. }))
        .count();
    assert_eq!(starts, 1, "{events:?}");
    assert!(matches!(
        events.last(),
        Some(TurnEvent::SpeechEnded {
            start_us: 260_000,
            end_us: 1_560_000,
            ..
        })
    ));
}

#[test]
fn barge_in_needs_longer_speech_while_the_agent_talks() {
    let mut det = TurnDetector::default();
    det.set_agent_speaking(true);
    // A 160 ms backchannel opens a turn but does not barge in.
    let mut events = run(&mut det, &frames(0.9, 160));
    events.extend(run(&mut det, &frames(0.0, 700)));
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, TurnEvent::BargeIn { .. }))
    );
    // Sustained speech barges in exactly once, timed from its start.
    let events = run(&mut det, &frames(0.9, 1_000));
    let barge: Vec<_> = events
        .iter()
        .filter(|e| matches!(e, TurnEvent::BargeIn { .. }))
        .collect();
    assert_eq!(barge, vec![&TurnEvent::BargeIn { at_us: 860_000 }]);
}

#[test]
fn max_duration_and_finish_close_open_turns() {
    let mut det = TurnDetector::new(TurnConfig {
        max_turn_us: Some(1_000_000),
        ..TurnConfig::default()
    });
    let events = run(&mut det, &frames(0.9, 1_100));
    assert!(events.iter().any(|e| matches!(
        e,
        TurnEvent::SpeechEnded {
            reason: EndReason::MaxDuration,
            ..
        }
    )));
    run(&mut det, &frames(0.9, 300));
    assert!(det.in_turn());
    assert!(matches!(det.finish(), Some(TurnEvent::SpeechEnded { .. })));
    assert!(!det.in_turn());
    assert_eq!(det.finish(), None);
}

proptest! {
    #[test]
    fn turn_events_are_well_formed(
        probs in prop::collection::vec(0.0f32..1.0, 0..600),
        agent in any::<bool>(),
    ) {
        let mut det = TurnDetector::default();
        det.set_agent_speaking(agent);
        let mut open: Option<u64> = None;
        let mut barged = false;
        let mut last_end = 0u64;
        for &p in &probs {
            for e in det.push(p, FRAME_US) {
                match e {
                    TurnEvent::SpeechStarted { at_us } => {
                        prop_assert!(open.is_none());
                        prop_assert!(at_us >= last_end);
                        open = Some(at_us);
                        barged = false;
                    }
                    TurnEvent::BargeIn { at_us } => {
                        prop_assert!(agent && !barged);
                        prop_assert_eq!(Some(at_us), open);
                        barged = true;
                    }
                    TurnEvent::SpeechEnded { start_us, end_us, .. } => {
                        prop_assert_eq!(Some(start_us), open);
                        prop_assert!(end_us > start_us && end_us <= det.now_us());
                        open = None;
                        last_end = end_us;
                    }
                }
            }
        }
        prop_assert_eq!(det.in_turn(), open.is_some());
    }
}

// ---- jitter buffer ------------------------------------------------------------------------

fn items(released: &[Released<u64>]) -> Vec<u64> {
    released
        .iter()
        .filter_map(|r| match r {
            Released::Item { seq, .. } => Some(*seq),
            Released::Gap { .. } => None,
        })
        .collect()
}

#[test]
fn reorders_within_the_window_and_drops_late_and_duplicate_frames() {
    let mut jb = JitterBuffer::new(1, 4);
    assert_eq!(jb.push(2, 2).1, vec![]);
    assert_eq!(jb.push(2, 2).0, PushOutcome::Duplicate);
    let (_, out) = jb.push(1, 1);
    assert_eq!(items(&out), vec![1, 2]);
    assert_eq!(jb.push(1, 1).0, PushOutcome::Late);
    assert_eq!((jb.late_count(), jb.duplicate_count()), (1, 1));
}

#[test]
fn a_frame_beyond_the_window_gives_up_the_oldest_hole() {
    let mut jb = JitterBuffer::new(1, 3);
    jb.push(2, 2);
    jb.push(3, 3);
    let (_, out) = jb.push(5, 5);
    assert_eq!(
        out,
        vec![
            Released::Gap { from: 1, to: 1 },
            Released::Item { seq: 2, item: 2 },
            Released::Item { seq: 3, item: 3 },
        ]
    );
    assert_eq!(jb.next_seq(), 4);
    assert_eq!(
        jb.flush(),
        vec![
            Released::Gap { from: 4, to: 4 },
            Released::Item { seq: 5, item: 5 }
        ]
    );
}

proptest! {
    #[test]
    fn every_sequence_is_released_once_or_reported_as_a_gap(
        window in 1usize..16,
        arrivals in prop::collection::vec(1u64..80, 0..200),
    ) {
        let mut jb = JitterBuffer::new(1, window);
        let mut out = Vec::new();
        for &seq in &arrivals {
            let (outcome, released) = jb.push(seq, seq);
            prop_assert!(jb.buffered() < window);
            if outcome != PushOutcome::Accepted {
                prop_assert!(released.is_empty());
            }
            out.extend(released);
        }
        out.extend(jb.flush());
        prop_assert_eq!(jb.buffered(), 0);
        // Releases tile 1..next_seq exactly, in order, with no adjacent or empty gaps.
        let mut expect = 1u64;
        for r in &out {
            match r {
                Released::Item { seq, item } => {
                    prop_assert_eq!(*seq, expect);
                    prop_assert_eq!(item, seq);
                    prop_assert!(arrivals.contains(seq));
                    expect += 1;
                }
                Released::Gap { from, to } => {
                    prop_assert_eq!(*from, expect);
                    prop_assert!(to >= from);
                    expect = to + 1;
                }
            }
        }
        prop_assert_eq!(expect, jb.next_seq());
        let max = arrivals.iter().copied().max().unwrap_or(0);
        prop_assert_eq!(jb.next_seq(), max + 1);
    }
}

#[test]
fn loud_speech_at_stream_start_and_rising_noise() {
    let mut framer = VadFramer::new(EnergyVad::default());
    let scored = framer.push(&tone(16_000, 200.0, 0.3));
    assert!(scored.iter().all(|s| s.probability > 0.9), "{scored:?}");
    // Background noise steps up by 20 dB: within one window it stops reading as speech.
    let mut framer = VadFramer::new(EnergyVad::default());
    framer.push(&vec![0.0005; 16_000]);
    let louder = framer.push(&vec![0.005; 16_000 * 3]);
    assert!(
        louder[louder.len() - 10..]
            .iter()
            .all(|s| s.probability < 0.1)
    );
}

#[test]
fn float_conversion_clamps() {
    assert_eq!(
        f32_to_i16(&[0.0, 1.5, -1.5, 0.5]),
        vec![0, 32767, -32767, 16384]
    );
}
