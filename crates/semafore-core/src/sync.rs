//! Synchronization primitives used by hand-written concurrent code in the kernel.
//!
//! Normal builds use `std`. Building with `RUSTFLAGS="--cfg semafore_loom"` swaps in loom's
//! model-checked versions so `tests/loom_edge.rs` can explore every interleaving of the edge
//! protocol. A custom cfg name is used because plain `--cfg loom` also switches tokio into its
//! own internal loom mode, which does not build outside tokio's test suite.

#[cfg(not(semafore_loom))]
pub(crate) use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(not(semafore_loom))]
pub(crate) use std::sync::{Arc, Mutex, MutexGuard};

#[cfg(semafore_loom)]
pub(crate) use loom::sync::atomic::{AtomicU64, Ordering};
#[cfg(semafore_loom)]
pub(crate) use loom::sync::{Arc, Mutex, MutexGuard};
