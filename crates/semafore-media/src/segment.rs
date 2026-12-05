//! Speakable segments from streamed model text.
//!
//! A speech model needs whole phrases: synthesizing token by token sounds broken, and waiting for
//! the full reply adds its whole generation time to the first audio. [`Segmenter`] cuts streamed
//! text at sentence ends, and at clause breaks once a segment is long enough, so the first audio
//! can start after the first sentence.
//!
//! Every input character appears in exactly one segment, in order: joining the segments gives
//! back the input. The space after a sentence end stays with the segment before it.

/// Where segments may end.
#[derive(Clone, Debug)]
pub struct SegmentConfig {
    /// A clause break (`,` `;` `:` followed by whitespace) ends a segment once it has at least
    /// this many characters.
    pub clause_min_chars: usize,
    /// A segment longer than this ends at its last whitespace, even without punctuation.
    pub max_chars: usize,
}

impl Default for SegmentConfig {
    fn default() -> Self {
        Self {
            clause_min_chars: 60,
            max_chars: 240,
        }
    }
}

/// Incremental text segmenter. Deterministic: segments do not depend on how input is chunked.
#[derive(Clone, Debug, Default)]
pub struct Segmenter {
    cfg: SegmentConfig,
    buffer: String,
}

impl Segmenter {
    pub fn new(cfg: SegmentConfig) -> Self {
        Self {
            cfg,
            buffer: String::new(),
        }
    }

    /// Adds text and returns the segments it completed.
    pub fn push(&mut self, text: &str) -> Vec<String> {
        self.buffer.push_str(text);
        let mut out = Vec::new();
        while let Some(end) = self.next_break() {
            let rest = self.buffer.split_off(end);
            out.push(std::mem::replace(&mut self.buffer, rest));
        }
        out
    }

    /// Ends the stream and returns what is left, if anything.
    pub fn finish(&mut self) -> Option<String> {
        let rest = std::mem::take(&mut self.buffer);
        (!rest.is_empty()).then_some(rest)
    }

    /// Byte offset where the first complete segment ends.
    ///
    /// A break after `.` `!` `?` `…` or a clause mark is decided by the next character alone:
    /// whitespace ends the segment right after it (so `3.5` never splits), anything else does
    /// not. Newlines and CJK sentence marks end a segment at once. Each decision depends only on
    /// text up to one character past the break, so the result is the same however the text was
    /// split into pushes, and a finished sentence is released as soon as its space arrives.
    fn next_break(&self) -> Option<usize> {
        let chars: Vec<(usize, char)> = self.buffer.char_indices().collect();
        let after = |i: usize| chars.get(i + 1).map_or(self.buffer.len(), |&(at, _)| at);
        let mut last_space = None;
        for (i, &(_, c)) in chars.iter().enumerate() {
            let count = i + 1;
            if c.is_whitespace() {
                last_space = Some(i);
            }
            if c == '\n' || is_wide_sentence_end(c) {
                return Some(after(i));
            }
            let ends_clause = matches!(c, ',' | ';' | ':') && count >= self.cfg.clause_min_chars;
            if is_sentence_end(c) || ends_clause {
                match chars.get(i + 1) {
                    None => return None,
                    Some(&(_, n)) if n.is_whitespace() => return Some(after(i + 1)),
                    Some(_) => {}
                }
            }
            if count > self.cfg.max_chars
                && let Some(space) = last_space
            {
                return Some(after(space));
            }
        }
        None
    }
}

fn is_sentence_end(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '…') || is_wide_sentence_end(c)
}

fn is_wide_sentence_end(c: char) -> bool {
    matches!(c, '。' | '！' | '？')
}
