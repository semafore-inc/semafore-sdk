//! Bounded ordered jitter window for one media track (Plan 29 D2).
//!
//! Frames arrive by track sequence number, possibly out of order, duplicated or missing. The
//! buffer releases them strictly in order. Every buffered frame is less than `window` sequence
//! numbers ahead of the next one to release (the next one itself is never buffered, so at most
//! `window - 1` frames wait; `window = 1` means no reordering). When a newer frame would exceed
//! that, the oldest missing numbers are given up and reported as a [`Released::Gap`]. Every sequence number from the first
//! expected one up to the newest released is accounted for exactly once, as an item or a gap.

use std::collections::BTreeMap;

/// What [`JitterBuffer::push`] did with a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PushOutcome {
    /// Buffered for in-order release.
    Accepted,
    /// The same sequence number is already buffered; the new copy was dropped.
    Duplicate,
    /// The sequence number was already released or given up as a gap.
    Late,
}

/// Output of the buffer, in sequence order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Released<T> {
    Item {
        seq: u64,
        item: T,
    },
    /// Sequence numbers `from..=to` never arrived in time.
    Gap {
        from: u64,
        to: u64,
    },
}

#[derive(Clone, Debug)]
pub struct JitterBuffer<T> {
    window: u64,
    next: u64,
    pending: BTreeMap<u64, T>,
    late: u64,
    duplicates: u64,
}

impl<T> JitterBuffer<T> {
    /// `first_seq` is the first expected sequence number (1 on the wire). `window` must be > 0.
    pub fn new(first_seq: u64, window: usize) -> Self {
        assert!(window > 0, "window must be positive");
        Self {
            window: window as u64,
            next: first_seq,
            pending: BTreeMap::new(),
            late: 0,
            duplicates: 0,
        }
    }

    /// The next sequence number to release.
    pub fn next_seq(&self) -> u64 {
        self.next
    }

    /// Frames held, always fewer than `window`.
    pub fn buffered(&self) -> usize {
        self.pending.len()
    }

    pub fn late_count(&self) -> u64 {
        self.late
    }

    pub fn duplicate_count(&self) -> u64 {
        self.duplicates
    }

    /// Adds a frame and returns what is now ready, in order.
    pub fn push(&mut self, seq: u64, item: T) -> (PushOutcome, Vec<Released<T>>) {
        if seq < self.next {
            self.late += 1;
            return (PushOutcome::Late, Vec::new());
        }
        if self.pending.contains_key(&seq) {
            self.duplicates += 1;
            return (PushOutcome::Duplicate, Vec::new());
        }
        self.pending.insert(seq, item);
        let mut out = Vec::new();
        // Keep every buffered number inside [next, next + window).
        let newest = self.pending.last_key_value().map_or(seq, |(&k, _)| k);
        if newest >= self.next + self.window {
            self.skip_to(newest + 1 - self.window, &mut out);
        }
        self.drain_ready(&mut out);
        (PushOutcome::Accepted, out)
    }

    /// Releases everything buffered, reporting the holes between, for example at track end.
    pub fn flush(&mut self) -> Vec<Released<T>> {
        let mut out = Vec::new();
        while let Some((&seq, _)) = self.pending.first_key_value() {
            self.skip_to(seq, &mut out);
            self.drain_ready(&mut out);
        }
        out
    }

    /// Gives up on every number below `target`, releasing any buffered among them.
    fn skip_to(&mut self, target: u64, out: &mut Vec<Released<T>>) {
        while self.next < target {
            if let Some(item) = self.pending.remove(&self.next) {
                out.push(Released::Item {
                    seq: self.next,
                    item,
                });
                self.next += 1;
                continue;
            }
            let hole_end = self
                .pending
                .first_key_value()
                .map_or(target, |(&k, _)| k.min(target));
            out.push(Released::Gap {
                from: self.next,
                to: hole_end - 1,
            });
            self.next = hole_end;
        }
    }

    fn drain_ready(&mut self, out: &mut Vec<Released<T>>) {
        while let Some(item) = self.pending.remove(&self.next) {
            out.push(Released::Item {
                seq: self.next,
                item,
            });
            self.next += 1;
        }
    }
}
