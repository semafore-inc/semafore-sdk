use semafore_core::testing::{Transcript, run_transcript};
use std::path::PathBuf;

/// Runs every transcript in `protocol/runtime/conformance/`.
#[test]
fn conformance_transcripts_pass() {
    let dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../protocol/runtime/conformance");
    let mut paths: Vec<_> = std::fs::read_dir(&dir)
        .expect("conformance dir")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    paths.sort();
    assert!(
        paths.len() >= 5,
        "expected transcripts in {}",
        dir.display()
    );
    let mut failures = Vec::new();
    for p in &paths {
        let t: Transcript = serde_json::from_str(&std::fs::read_to_string(p).unwrap())
            .unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        if let Err(e) = run_transcript(&t) {
            failures.push(e);
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
