# Semafore Runtime SDK

Rust core for realtime multimodal agents, with Python bindings first and TypeScript next.
Design: [Plan 30](../docs/plan/30-semafore-runtime-sdk.md) · decision: [ADR-125](../docs/adr/0125-rust-core-for-semafore-runtime-sdk.md) ·
wire contract: [Plan 29 D2](../docs/plan/29-agent-runtime-contract.md).

| Crate | Purpose |
|---|---|
| `semafore-protocol` | Wire types (source of truth for `protocol/runtime/v1/*.schema.json`) and version negotiation |
| `semafore-core` | Session reducer, versioned context, task machine, bounded edges, dynamic stream graph, conformance harness |
| `semafore-actions` | Durable actions (Plan 29 D4): proposals, signed decisions, atomic claims; one document per session over a small `StoreBackend` (SQLite, PostgreSQL behind feature `postgres`, in-memory, or Python backends such as SQLAlchemy) with a backend test kit |

```bash
make sdk-test       # fmt, clippy -D warnings, tests, schema drift, conformance transcripts
make sdk-schemas    # regenerate protocol/runtime/v1 after changing protocol types
make sdk-pg-test    # semafore-actions on PostgreSQL 17 with verified TLS (throwaway Docker container)
```

Licensed under Apache-2.0.
