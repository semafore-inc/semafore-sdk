# semafore (Python)

Python SDK for the Semafore Runtime. The runtime kernel is Rust (`../crates`); this package
binds it with PyO3. See [`../README.md`](../README.md) and
[Plan 30](../../docs/plan/30-semafore-runtime-sdk.md).

```bash
cd sdk/python
uv venv .venv && uv pip install --python .venv/bin/python maturin pytest
.venv/bin/maturin develop
.venv/bin/pytest
```

## Explicit application events and provider attribution

Clients opt in with `required=("text.control", "app.events")` (or optional negotiation).
Handlers call `ctx.publish("state.changed", {"count": 1})` to enqueue an explicit `app.event`.
Committed context stays private. Topics start with a letter and contain at most 64 ASCII
letters/digits or `._/-`; JSON data is at most 16 KiB and the complete frame must fit the
negotiated control-frame cap. Invalid/unnegotiated publications and full/closed inboxes raise.
Task publications are fenced on current native task state, deadline, originating turn and read
dependencies at publication. Events retain normal session sequencing, replay and backpressure.

`ctx.request_context` is a typed `ProviderContext(session_id, generation?, output_id?)` from
its native handle. The responsive driver populates `ChatRequest.context`, and speech providers
can override `synthesize_with_context(text, voice, context)`; existing `synthesize` overrides
continue working. `Utterance.context` identifies native transcription sessions. Explicit model
calls accept `await model.complete(prompt, context=ctx.request_context)`. Standalone calls may
have no context. This metadata is attribution, never authorization, and built-in model requests
do not inject it into remote bodies or prompts.
