//! Semafore Runtime kernel.
//!
//! Two planes (Plan 30, ADR-125):
//! - the control plane, a deterministic [`reducer::SessionReducer`] per session that is the only
//!   writer of generation, context, tasks, commands and topology;
//! - the data plane, a dynamic [`graph::Graph`] of async nodes joined by bounded
//!   [`edge`]s, where cycles are allowed through feedback edges.
//!
//! Fencing happens at exactly two commit points: client egress (no output from a closed
//! generation) and context commit (no result whose dependencies changed). Cancellation only
//! saves compute.

pub mod context;
pub mod edge;
pub mod graph;
pub mod ledger;
pub mod reducer;
mod sync;
pub mod task;
pub mod testing;
pub mod topology;

pub use semafore_protocol as protocol;
