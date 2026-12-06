//! Silero VAD on tract. The model is fetched by `make sdk-models` into `target/models` (or set
//! `SEMAFORE_SILERO_MODEL`); the speech sample is synthesized there on macOS. Tests that need a
//! missing asset say so and pass, so a fresh checkout still builds and tests offline.
#![cfg(feature = "silero")]

use semafore_media::silero::{SILERO_FRAME, SileroError, SileroModel};
use semafore_media::vad::{EnergyVad, EnergyVadConfig, Vad, VadFramer};
use std::path::PathBuf;
use std::sync::OnceLock;

fn assets() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/models")
}

fn model() -> Option<SileroModel> {
    static MODEL: OnceLock<Option<SileroModel>> = OnceLock::new();
    MODEL
        .get_or_init(|| {
            let path = std::env::var_os("SEMAFORE_SILERO_MODEL")
                .map_or_else(|| assets().join("silero_vad_16k_op15.onnx"), PathBuf::from);
            if !path.exists() {
                eprintln!(
                    "skipped: no Silero model at {} (make sdk-models)",
                    path.display()
                );
                return None;
            }
            Some(SileroModel::load(&path).expect("the pinned model loads"))
        })
        .clone()
}

/// 16 kHz mono speech from the synthesized sample, if present.
fn speech() -> Option<Vec<f32>> {
    let wav = std::fs::read(assets().join("speech.wav")).ok()?;
    let data = wav.windows(4).position(|w| w == b"data")? + 8;
    Some(
        wav[data..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0)
            .collect(),
    )
}

fn tone(seconds: f32) -> Vec<f32> {
    (0..(16_000.0 * seconds) as usize)
        .map(|i| 0.4 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16_000.0).sin())
        .collect()
}

fn probabilities<V: Vad>(vad: V, audio: &[f32]) -> Vec<f32> {
    VadFramer::new(vad)
        .push(audio)
        .into_iter()
        .map(|s| s.probability)
        .collect()
}

fn share_above(p: &[f32], threshold: f32) -> f32 {
    p.iter().filter(|&&x| x > threshold).count() as f32 / p.len().max(1) as f32
}

#[test]
fn a_missing_or_foreign_file_is_a_clear_error() {
    let err = SileroModel::load("/nonexistent/silero.onnx").unwrap_err();
    assert!(matches!(err, SileroError::Load { .. }), "{err}");
    let not_a_model = std::env::temp_dir().join("semafore-not-a-model.onnx");
    std::fs::write(&not_a_model, b"definitely not protobuf").unwrap();
    assert!(SileroModel::load(&not_a_model).is_err());
    std::fs::remove_file(not_a_model).ok();
}

#[test]
fn silence_scores_low_and_frames_are_32ms() {
    let Some(model) = model() else { return };
    let vad = model.detector();
    assert_eq!((vad.sample_rate(), vad.frame_len()), (16_000, SILERO_FRAME));
    let p = probabilities(vad, &vec![0.0; 16_000]);
    assert_eq!(p.len(), 31);
    assert!(p.iter().all(|&x| x < 0.1), "{p:?}");
}

#[test]
fn a_steady_tone_is_not_speech_unlike_for_the_energy_detector() {
    let Some(model) = model() else { return };
    let audio = tone(2.0);
    let silero = probabilities(model.detector(), &audio);
    assert!(share_above(&silero, 0.5) < 0.1, "{silero:?}");
    let energy = probabilities(
        EnergyVad::new(EnergyVadConfig {
            sample_rate: 16_000,
            ..EnergyVadConfig::default()
        }),
        &audio,
    );
    assert!(share_above(&energy, 0.5) > 0.9);
}

#[test]
fn speech_is_detected_between_silences() {
    let Some(model) = model() else { return };
    let Some(speech) = speech() else {
        eprintln!("skipped: no speech sample (make sdk-models on macOS)");
        return;
    };
    let mut audio = vec![0.0; 16_000];
    audio.extend(&speech);
    audio.extend(vec![0.0; 16_000]);
    let p = probabilities(model.detector(), &audio);
    let lead = &p[..30];
    let tail = &p[p.len() - 20..];
    let body = &p[31..31 + speech.len() / SILERO_FRAME];
    assert!(lead.iter().chain(tail).all(|&x| x < 0.2), "{p:?}");
    assert!(share_above(body, 0.5) > 0.6, "{body:?}");
}

#[test]
fn detectors_keep_separate_state_and_reset_cleanly() {
    let Some(model) = model() else { return };
    let audio: Vec<f32> = speech().unwrap_or_else(|| tone(1.0));
    let first = probabilities(model.detector(), &audio);
    // Another stream running in between changes nothing.
    let mut busy = model.detector();
    let mut other = model.detector();
    let mut interleaved = Vec::new();
    for frame in audio.as_chunks::<SILERO_FRAME>().0 {
        other.speech_probability(&tone(0.032)[..SILERO_FRAME]);
        interleaved.push(busy.speech_probability(frame));
    }
    assert_eq!(interleaved, first);
    // After reset a detector scores the stream exactly as a new one does.
    busy.reset();
    let again: Vec<f32> = audio
        .as_chunks::<SILERO_FRAME>()
        .0
        .iter()
        .map(|f| busy.speech_probability(f))
        .collect();
    assert_eq!(again, first);
    assert_eq!(busy.errors(), 0);
}
