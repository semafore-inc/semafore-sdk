use proptest::prelude::*;
use semafore_media::aec::{EchoCanceller, EchoConfig, ReferenceBuffer};

const RATE: usize = 16_000;

/// Deterministic speech-like signal: noise shaped by syllables of varying loudness with pauses.
fn speechlike(seed: u64, seconds: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut rand = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    };
    let n = (RATE as f32 * seconds) as usize;
    let syllable = RATE * 120 / 1000;
    let mut out = Vec::with_capacity(n);
    let mut level = 0.0;
    let mut prev = 0.0f32;
    for i in 0..n {
        if i % syllable == 0 {
            let r = rand();
            level = if r < -0.5 {
                0.0
            } else {
                0.05 + 0.2 * (r + 1.0) / 2.0
            };
        }
        // Low-passed noise sounds (and correlates) more like a voice than white noise.
        prev = 0.7 * prev + 0.3 * rand();
        let env = level * (std::f32::consts::PI * (i % syllable) as f32 / syllable as f32).sin();
        out.push(env * prev * 3.0);
    }
    out
}

/// The room: `delay` samples late, through a short echo path.
fn echo_of(reference: &[f32], delay: usize) -> Vec<f32> {
    let path = [(0usize, 0.5f32), (40, 0.2), (90, -0.1)];
    (0..reference.len())
        .map(|i| {
            path.iter()
                .filter_map(|&(k, g)| i.checked_sub(delay + k).map(|j| g * reference[j]))
                .sum()
        })
        .collect()
}

fn power_db(x: &[f32]) -> f32 {
    let p = x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32;
    10.0 * p.max(1e-12).log10()
}

fn run(aec: &mut EchoCanceller, mic: &[f32], reference: &[f32], chunk: usize) -> Vec<f32> {
    let mut out = Vec::new();
    for (m, r) in mic.chunks(chunk).zip(reference.chunks(chunk)) {
        out.extend(aec.process(m, r));
    }
    out
}

#[test]
fn reference_buffer_places_clears_and_zero_fills() {
    let mut b = ReferenceBuffer::default();
    assert_eq!(b.read(0, 3), vec![0.0; 3]);
    b.write(10, &[1.0, 2.0]);
    b.write(12, &[3.0]);
    b.write(20, &[4.0, 5.0]);
    assert_eq!(b.end(), Some(22));
    assert_eq!(b.read(9, 5), vec![0.0, 1.0, 2.0, 3.0, 0.0]);
    assert_eq!(b.read(19, 4), vec![0.0, 4.0, 5.0, 0.0]);
    b.clear_from(21);
    assert_eq!(b.read(20, 2), vec![4.0, 0.0]);
    b.clear_from(11);
    assert_eq!(b.read(10, 3), vec![1.0, 0.0, 0.0]);
    assert_eq!(b.end(), Some(11));
    b.write(11, &[7.0]); // continues the segment at 10
    b.write(30, &[8.0]);
    b.prune_before(12); // whole segments only: 10..12 ends at 12
    assert_eq!(b.read(10, 2), vec![0.0, 0.0]);
    assert_eq!(b.read(30, 1), vec![8.0]);
}

#[test]
fn finds_the_delay_and_cancels_the_echo() {
    let reference = speechlike(1, 6.0);
    let delay = 2_000; // 125 ms
    let mic = echo_of(&reference, delay);
    let mut aec = EchoCanceller::new(EchoConfig::default());
    let out = run(&mut aec, &mic, &reference, 320);
    assert_eq!(out.len(), mic.len());
    let start = aec.delay_samples().expect("delay found");
    assert!(
        start <= delay && delay + 90 < start + 512,
        "filter at {start}..{} misses the echo path at {delay}..{}",
        start + 512,
        delay + 90
    );
    assert!(aec.converged());
    // The last two seconds: echo removed, before and after residual suppression.
    let tail = mic.len() - 2 * RATE;
    let removed = power_db(&mic[tail..]) - power_db(&out[tail..]);
    assert!(removed > 25.0, "echo reduced by only {removed:.1} dB");
    assert_eq!(aec.stats().delay_changes, 1);
}

#[test]
fn echo_is_suppressed_before_the_delay_is_known() {
    let reference = speechlike(2, 1.0);
    let mic = echo_of(&reference, 2_000);
    let mut aec = EchoCanceller::new(EchoConfig::default());
    let out = run(&mut aec, &mic, &reference, 160);
    // Within the first second no delay estimate exists, yet echo frames are attenuated.
    assert!(aec.delay_samples().is_none());
    let removed = power_db(&mic) - power_db(&out);
    assert!(removed > 20.0, "only {removed:.1} dB before convergence");
}

#[test]
fn the_user_is_heard_over_the_echo_and_the_filter_survives_double_talk() {
    let reference = speechlike(3, 8.0);
    let echo = echo_of(&reference, 2_000);
    let near = speechlike(99, 8.0);
    // The user talks, louder than the echo, from 4 s to 6 s.
    let talk = 4 * RATE..6 * RATE;
    let mic: Vec<f32> = (0..echo.len())
        .map(|i| {
            echo[i]
                + if talk.contains(&i) {
                    2.0 * near[i]
                } else {
                    0.0
                }
        })
        .collect();
    let mut aec = EchoCanceller::new(EchoConfig::default());
    let out = run(&mut aec, &mic, &reference, 320);
    // During double talk the user's voice dominates the output.
    let user = &near[talk.clone()];
    let got = &out[talk.clone()];
    let err: Vec<f32> = got.iter().zip(user).map(|(o, u)| o - 2.0 * u).collect();
    let snr = power_db(&user.iter().map(|u| 2.0 * u).collect::<Vec<_>>()) - power_db(&err);
    assert!(
        snr > 6.0,
        "user speech kept at only {snr:.1} dB over residual echo"
    );
    assert!(aec.stats().double_talk_frames > 50, "{:?}", aec.stats());
    // Afterwards the echo is still cancelled: the filter did not diverge.
    let tail = 7 * RATE;
    let removed = power_db(&mic[tail..]) - power_db(&out[tail..]);
    assert!(removed > 20.0, "after double talk only {removed:.1} dB");
}

#[test]
fn without_reference_the_microphone_passes_unchanged() {
    let near = speechlike(5, 2.0);
    let mut aec = EchoCanceller::new(EchoConfig::default());
    let mut out = Vec::new();
    for chunk in near.chunks(333) {
        out.extend(aec.process(chunk, &[]));
    }
    let whole = near.len() / 160 * 160;
    assert_eq!(out, near[..whole]);
    assert_eq!(aec.stats().suppressed_frames, 0);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]
    /// Output never depends on how input is chunked.
    #[test]
    fn chunking_never_changes_output(cuts in prop::collection::vec(1usize..700, 1..40)) {
        let cfg = EchoConfig { taps: 64, max_delay_ms: 60, window_frames: 30, estimate_every: 5, ..EchoConfig::default() };
        let reference = speechlike(7, 0.8);
        let mic = echo_of(&reference, 400);
        let mut whole = EchoCanceller::new(cfg.clone());
        let expected = whole.process(&mic, &reference);
        let mut split = EchoCanceller::new(cfg);
        let mut got = Vec::new();
        let mut at = 0;
        for c in cuts.iter().cycle() {
            if at >= mic.len() { break; }
            let end = (at + c).min(mic.len());
            got.extend(split.process(&mic[at..end], &reference[at..end]));
            at = end;
        }
        prop_assert_eq!(got, expected);
    }
}
