# Semafore Runtime SDK

Build realtime multimodal agents (voice, vision, world models) on one Rust runtime, in Python
or TypeScript. The runtime owns turn taking, interrupts, the output fence, versioned context
and task scheduling; your code supplies tools, handlers and tasks.

| Install | Package |
|---|---|
| `pip install semafore` | Python agents ([python/README.md](python/README.md)) |
| `npm install @semafore-inc/runtime` | TypeScript agents ([typescript/runtime/README.md](typescript/runtime/README.md)) |
| `npm install @semafore-inc/client` | Browser and Node client ([typescript/client/README.md](typescript/client/README.md)) |
| `cargo add semafore-server` | The runtime itself, from Rust |

The wire protocol is in [protocol/v1](protocol/v1) (JSON Schema) and every binding passes the
transcripts in [protocol/conformance](protocol/conformance).

| Crate | Purpose |
|---|---|
| `semafore-protocol` | Wire types (source of truth for `protocol/v1/*.schema.json`) and version negotiation |
| `semafore-core` | Session reducer, versioned context, task machine, bounded edges, dynamic stream graph, conformance harness |
| `semafore-media` | PCM and Opus, resampling, voice activity (energy and Silero), turn detection, echo cancellation, jitter buffering |
| `semafore-models` | Chat, speech, realtime duplex (OpenAI Realtime, Gemini Live, vLLM-Omni) and world-model adapters, plus scripted fakes |
| `semafore-actions` | Durable actions: proposals, signed decisions, atomic claims and readback over a small `StoreBackend` (SQLite, PostgreSQL, in-memory, or your own) with a backend test kit |
| `semafore-server` | Session driver; WebSocket and WebRTC transports; resident reattach |
| `semafore-py`, `semafore-node` | The Python and Node bindings (shipped inside `semafore` and `@semafore-inc/runtime`, not published as crates) |

```bash
make test           # fmt, clippy -D warnings, Rust, Python, TypeScript, loom
make schemas        # regenerate protocol/v1 after changing protocol types
make pg-test        # semafore-actions on PostgreSQL 17 with verified TLS (throwaway Docker container)
make package-check  # what a release would publish, without publishing
```

Releases: [RELEASING.md](RELEASING.md).

Licensed under Apache-2.0.
