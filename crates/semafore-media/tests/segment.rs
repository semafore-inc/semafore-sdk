use proptest::prelude::*;
use semafore_media::segment::{SegmentConfig, Segmenter};

fn segment_all(cfg: &SegmentConfig, pieces: &[&str]) -> Vec<String> {
    let mut s = Segmenter::new(cfg.clone());
    let mut out: Vec<String> = pieces.iter().flat_map(|p| s.push(p)).collect();
    out.extend(s.finish());
    out
}

#[test]
fn cuts_at_sentence_ends_keeping_trailing_space() {
    let cfg = SegmentConfig::default();
    let got = segment_all(&cfg, &["Hello there. How", " are you? Fine!", " Bye"]);
    assert_eq!(got, ["Hello there. ", "How are you? ", "Fine! ", "Bye"]);
}

#[test]
fn waits_for_what_follows_a_period() {
    let mut s = Segmenter::new(SegmentConfig::default());
    // "3." could be "3.5": no break until the next character arrives.
    assert!(s.push("It costs 3.").is_empty());
    assert!(s.push("5 dollars.").is_empty());
    assert_eq!(s.push(" Ok"), ["It costs 3.5 dollars. "]);
    assert_eq!(s.finish().as_deref(), Some("Ok"));
}

#[test]
fn a_finished_sentence_is_released_when_its_space_arrives() {
    let mut s = Segmenter::new(SegmentConfig::default());
    assert!(s.push("Done.").is_empty());
    assert_eq!(s.push(" "), ["Done. "]);
    assert_eq!(s.push("  Next"), Vec::<String>::new());
    assert_eq!(s.finish().as_deref(), Some("  Next"));
}

#[test]
fn long_clauses_and_long_runs_are_cut() {
    let clauses = SegmentConfig {
        clause_min_chars: 10,
        max_chars: 40,
    };
    assert_eq!(
        segment_all(&clauses, &["Short, then a longer clause, and more"]),
        ["Short, then a longer clause, ", "and more"]
    );
    let cfg = SegmentConfig {
        clause_min_chars: 10,
        max_chars: 20,
    };
    let got = segment_all(&cfg, &["one two three four five six seven eight"]);
    assert!(got.iter().all(|s| s.chars().count() <= 21), "{got:?}");
    assert_eq!(got.concat(), "one two three four five six seven eight");
}

#[test]
fn newlines_and_wide_marks_end_segments() {
    let cfg = SegmentConfig::default();
    assert_eq!(segment_all(&cfg, &["a\nb"]), ["a\n", "b"]);
    assert_eq!(segment_all(&cfg, &["你好。再见"]), ["你好。", "再见"]);
}

proptest! {
    /// Segments never depend on how the text was split, and always join back to the input.
    #[test]
    fn chunking_never_changes_segments(
        words in prop::collection::vec(
            prop::sample::select(vec!["hi", "the", "3.5", "end.", "why?", "wow!", "a,", "b;", "\n", "x:", "é…", "。"]),
            0..60,
        ),
        cuts in prop::collection::vec(0usize..400, 0..12),
    ) {
        let text = words.join(" ");
        let cfg = SegmentConfig { clause_min_chars: 8, max_chars: 30 };
        let whole = segment_all(&cfg, &[&text]);
        let mut bounds: Vec<usize> = cuts
            .into_iter()
            .map(|c| c % (text.len() + 1))
            .filter(|&c| text.is_char_boundary(c))
            .collect();
        bounds.sort_unstable();
        let mut pieces = Vec::new();
        let mut from = 0;
        for b in bounds {
            pieces.push(&text[from..b]);
            from = b;
        }
        pieces.push(&text[from..]);
        let split = segment_all(&cfg, &pieces);
        prop_assert_eq!(&split, &whole);
        prop_assert_eq!(whole.concat(), text);
        prop_assert!(whole.iter().all(|s| !s.is_empty()));
    }
}
